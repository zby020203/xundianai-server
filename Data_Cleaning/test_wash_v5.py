"""离线模拟教师、断点、训练集构建与 Round 7 推理；仅写临时目录。"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from PIL import Image

import common
import wash_v5 as w
import step5_vlm_pseudo as teacher
import step6_build_sft as legacy
import build_v5 as build
import eval_round7 as evaluation
import batch_predict
from audit import round7 as spec, pipeline


def raw(**changes):
    fields = dict(around="旁边有袋装零食", behind="后方是空层板", depth_insufficient=True,
                  scene="snack_shelf", scene_error=True, is_screen=False,
                  other_beverage_obs="检查相邻货架和背景，仅见同款元气饮料和零食",
                  other_beverage_type="", other_beverage_position="", other_beverage_present="no",
                  confidence=0.93, evidence="零食货架上陈列一排元气饮料")
    fields.update(changes)
    return fields


def response(body, finish="stop"):
    reply = Mock(status_code=200)
    reply.json.return_value = {"choices": [{"message": {"content": json.dumps(body, ensure_ascii=False)},
                                           "finish_reason": finish}]}
    return reply


class ContractTest(unittest.TestCase):
    def test_fields(self):
        answer, issues = spec.from_wash(raw())
        self.assertEqual(issues, [])
        self.assertEqual(tuple(answer), spec.FIELDS)
        self.assertEqual(len(answer), 11)
        self.assertEqual(answer["reason"], raw()["evidence"])
        self.assertEqual(answer["depth"], "no")
        self.assertNotIn("single_row", spec.PROMPT)
        self.assertNotIn("empty_bottle", spec.WASH_PROMPT)
        self.assertEqual(w.tri(answer)["pseudo_other_beverage"], 0)
        self.assertEqual(spec.from_wash(raw(depth_insufficient=False, behind="后方仍有元气"))[0]["depth"], "yes")
        self.assertEqual(teacher.derive_tri_state(raw())["other_beverage"], 0)
        self.assertEqual(teacher.derive_tri_state(raw(other_beverage_obs="unknown"))["other_beverage"], "")

    def test_unknown_is_valid_not_missing(self):
        r = raw(scene="unknown", scene_error="unknown", depth_insufficient="unknown",
                behind="前排把后方完全挡住", other_beverage_present="unknown",
                other_beverage_obs="右上角仅露出蓝色瓶盖，无法分辨是否为饮料")
        answer, issues = spec.from_wash(r)
        self.assertFalse(issues)
        self.assertEqual(answer["scene"], "unknown")
        self.assertEqual(w.tri(answer)["pseudo_scene"], "")
        self.assertEqual(w.tri(answer)["pseudo_other_beverage"], "")
        del r["other_beverage_present"]
        self.assertTrue(spec.from_wash(r)[1])

    def test_screen(self):
        r = raw(scene="screen", is_screen=True, scene_error="unknown", depth_insufficient="unknown",
                other_beverage_present="unknown", other_beverage_obs="翻拍显示器，不适用")
        d, issues = spec.from_wash(r)
        self.assertFalse(issues)
        self.assertEqual(w.tri(d), dict(pseudo_scene="", pseudo_depth="", pseudo_screen=1,
                                        pseudo_other_beverage=""))

    def test_invalid(self):
        for change in [dict(scene="unknown"), dict(scene="bad"), dict(scene_error=False),
                       dict(other_beverage_obs="unknown"), dict(other_beverage_position="左下角"),
                       dict(other_beverage_present="yes"), dict(other_beverage_present=False),
                       dict(other_beverage_obs="后排可见其他饮料"), dict(is_screen=True),
                       dict(around="unknown"), dict(behind=""), dict(confidence=1.4),
                       dict(depth_insufficient=False, behind="后方是空层板")]:
            with self.subTest(change=change):
                d, errors = spec.from_wash(raw(**change))
                self.assertTrue(errors)
                self.assertNotEqual(d["scene"], "other")

    def test_model(self):
        positive = raw(other_beverage_obs="右侧一排不同包装的水，标签模糊", other_beverage_type="包装水",
                       other_beverage_position="右侧", other_beverage_present="yes")
        d, errors = spec.from_wash(positive)
        self.assertFalse(errors)
        self.assertEqual(w.tri(d)["pseudo_other_beverage"], 1)
        with patch.object(teacher.requests, "post", return_value=response(positive)) as post:
            res = teacher.call_cloud(common.load_config()["wash"]["api"], Image.new("RGB", (8, 8)), "mock")
            self.assertEqual(res["parsed"], positive)
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["messages"][0]["content"][0]["text"], spec.WASH_PROMPT)
            post.return_value = response(positive, "length")
            self.assertEqual(teacher.call_cloud(common.load_config()["wash"]["api"],
                             Image.new("RGB", (8, 8)), "mock")["status"], "incomplete")

    def test_locked_near_duplicate(self):
        work = [dict(image_id=i, canonical_path=i) for i in ("a", "b", "c")]
        good = [dict(r, **{k: "" for k in ("pseudo_scene", "pseudo_depth", "pseudo_screen",
                                            "pseudo_other_beverage", "scene")}) for r in work[1:]]
        tr, te, meta = build.split(work, good, {"a"}, set(), lambda *_: {0: [0, 1], 2: [2]})
        self.assertEqual(tr, ["c"])
        self.assertEqual(te, [])
        self.assertEqual(meta["missing_locked_ids"], ["a"])


class FlowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        (root / "canonical").mkdir()
        self.work = []
        for i in range(3):
            name = f"canonical/{i}.jpg"
            im = Image.new("L", (72, 64))
            im.putdata([255 if (x // 8 + (x // 72 // 8) * i) % (i + 2) else 0 for x in range(72*64)])
            im.save(root / name)
            self.work.append(dict(image_id=str(i), canonical_path=name, image_path=name, stratum="depth"))
        w.write_table(root / "work.csv", self.work, w.BASE)
        w.write_json(root / "lock.json", {"split": {"content_grouped": True,
                        "near_dup_hamming": 6, "test_ids": ["2"]}})
        (root / "exclude.txt").write_text("")
        cfg = common.load_config()
        cfg["wash"]["sample"]["total"] = 3
        cfg["wash"]["api"].update(api_key_env="TEST_WASH_KEY", delay_seconds=0)
        for ctx in [
                patch.multiple(common, ROOT=root, OUTPUTS=root, CANONICAL=root/"canonical",
                               WORKLIST_PATH=root/"work.csv", load_config=lambda: cfg, load_env=lambda: []),
                patch.object(w, "ROOT", root/"wash_v5"),
                patch.multiple(build, OUT=root/"sft_gpt_v5", LOCK=root/"lock.json", EXCLUDE=root/"exclude.txt"),
                patch.dict(os.environ, TEST_WASH_KEY="mock"),
                patch.object(teacher.requests, "post", side_effect=AssertionError("禁止网络"))]:
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_resume_and_sft(self):
        call = Mock(side_effect=[dict(status="ok", parsed=raw()), dict(status="error", error="temporary"),
                                dict(status="ok", parsed=raw(behind="unknown")),
                                dict(status="ok", parsed=raw()), dict(status="ok", parsed=raw())])
        with redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", ["step5", "--dry-run"]):
                self.assertEqual(w.main(call), 0)
                call.assert_not_called()
            with patch.object(sys, "argv", ["step5", "--run"]):
                self.assertEqual(w.main(call), 1)
                with (w.ROOT/w.LEDGER).open("ab") as f:
                    f.write(b'{"partial"')
                self.assertEqual(w.main(call), 1)
                self.assertEqual(call.call_count, 4)
            with patch.object(sys, "argv", ["step5", "--run", "--retry-invalid"]):
                self.assertEqual(w.main(call), 0)
                self.assertEqual(w.main(call), 0)
                self.assertEqual(call.call_count, 5)
            self.assertEqual(len(common.read_csv(w.ROOT/w.CSV)), 3)
            with self.assertRaises(ValueError):
                w.load_attempts(self.work, {"version": "bad"})
            with patch.object(sys, "argv", ["step6", "--build"]):
                self.assertEqual(build.main(legacy._content_groups, 6), 0)
            items = json.loads((build.OUT/"sft_test.json").read_text())
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["messages"][0]["content"], spec.Round7Client({}).prompt + "<image>")
            with patch.object(sys, "argv", ["eval", "--test", str(build.OUT/"sft_test.json"), "--dry-run"]):
                self.assertEqual(evaluation.main(), 0)
            self.assertTrue(common.read_csv(build.OUT/"head_train.csv"))

    def test_inference(self):
        d, _ = spec.from_wash(raw(scene="other", depth_insufficient=False, behind="正后方仍有元气饮料"))
        with patch.object(pipeline, "Index") as index, patch.object(pipeline, "Detector"), \
                patch.object(pipeline, "Prescreen") as ps, patch.object(pipeline, "Embedder"), \
                patch.object(spec.Round7Client, "available", return_value=True), \
                patch.object(teacher.requests, "post", return_value=response(d)) as post:
            index.load.return_value.size = 0
            ps.return_value.categories = ["scene_error"]
            ps.return_value.predict.return_value = {"status": "ok", "pass_through": True}
            pipe = batch_predict.E.make_pipeline("after", ["scene_error"], business=True, round7=True)
            row = batch_predict._one(pipe, self.root/"canonical/0.jpg")
            self.assertEqual(row["是否进入稽查名单"], "是")
            self.assertEqual(row["专项问卷版本"], spec.VERSION)
            self.assertEqual(row["VLM空瓶数量"], "")
            post.assert_called_once()
            self.assertEqual(post.call_args.kwargs["json"]["messages"][0]["content"][0]["text"], spec.PROMPT)
            post.return_value = response(dict(d, other_beverage_obs="unknown"))
            self.assertEqual(batch_predict._one(pipe, self.root/"canonical/0.jpg")["是否进入稽查名单"], "否")


if __name__ == "__main__":
    unittest.main()
