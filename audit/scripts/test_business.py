"""业务回归。只用临时生成的图片和模拟响应，不加载权重、不调用服务。"""
import json
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Data_Cleaning"))
import batch_predict as batch
import eval_business
from audit import business_rules, pipeline, rules, vlm
from audit.beverage_check import BeverageClient
from audit.vlm import VLMClient


def decision(raw, check=None):
    v = VLMClient._normalize(raw, [])
    v["status"] = raw.get("status", "ok")
    hits = {"scene_error": rules.rule_scene_error(v), "depth": rules.rule_depth(v)}
    return business_rules.decide(v, hits, check)


def answer(value="no"):
    return {"other_beverage_present": value, "other_beverage_type": "",
            "other_beverage_position": "", "evidence": "可见范围仅元气饮料及零食"}


def response(body, finish="stop"):
    r = Mock(status_code=200)
    text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
    r.json.return_value = {"choices": [{"message": {"content": text}, "finish_reason": finish}]}
    return r


class RuleTest(unittest.TestCase):
    def test_matrix(self):
        for scene, depth, state in product(
                ("drink_shelf", "table", "other_shelf", "other", "unknown", "screen"),
                ("yes", "no", "unknown"), ("yes", "no", "unknown")):
            with self.subTest(scene=scene, depth=depth, state=state):
                raw = dict(scene=scene, depth=depth)
                want = scene == "other" or (scene in ("table", "other_shelf") and depth == "no")
                first = decision(raw)
                self.assertEqual(first["candidate"], want)
                self.assertFalse(first["suspected"])
                out = decision(raw, dict(status="ok", other_beverage_present=state))
                self.assertEqual(out["suspected"], want and state == "no")
                if want and state == "unknown":
                    self.assertEqual(out["decision"], "review")

    def test_abstain(self):
        self.assertEqual(decision(dict(scene="table", depth="unknown"))["decision"], "review")
        self.assertEqual(decision(dict(scene="other", is_screen=True))["decision"], "excluded")
        for status in ("empty_response", "error", "unavailable", "parse_error", "incomplete"):
            self.assertEqual(decision(dict(status=status))["decision"], "failed")
            self.assertEqual(decision(dict(scene="other"), dict(status=status))["decision"], "failed")

    @patch("audit.vlm.requests.post")
    def test_malformed_check(self, post):
        client = BeverageClient({}, {})
        im = Image.new("RGB", (8, 8))
        bad = [response({}), response(""), response("not json"), response("[]"),
               response(answer(), "length"), response(answer("false")),
               response(dict(answer(), evidence=" ")), response(dict(answer(), evidence=1)),
               response(dict(answer(), other_beverage_position="右上角")),
               response('{"other_beverage_present":"yes",' + json.dumps(answer())[1:]),
               response({"other_beverage_present": "no"}), response({"scene": "table"})]
        for obj in bad:
            post.return_value = obj
            out = client.judge(im)
            self.assertNotEqual(out.get("other_beverage_present"), "no")
            self.assertFalse(decision(dict(scene="other"), out)["suspected"])


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.img = self.root / "sample.jpg"
        Image.new("RGB", (320, 240), "gray").save(self.img)
        for name in ("Detector", "Prescreen", "Embedder", "Index"):
            mock = self.mock(pipeline, name)
            if name == "Index":
                mock.load.return_value.size = 0
            if name == "Prescreen":
                self.prescreen = mock.return_value
                self.prescreen.categories = ["scene_error"]
                self.prescreen.predict.return_value = dict(status="ok", pass_through=True)
        self.mock(batch.E, "start_serving").side_effect = AssertionError("不允许切换模型")
        self.mock(VLMClient, "available").return_value = True
        self.post = self.mock(vlm.requests, "post")
        self.pipe = batch.E.make_pipeline("after", ["scene_error"], business=True)

    def mock(self, obj, attr):
        ctx = patch.object(obj, attr)
        self.addCleanup(ctx.stop)
        return ctx.start()

    def test_scene_only_preserves_depth(self):
        self.post.side_effect = [response(dict(scene="table", depth="no")), response(answer())]
        result = self.pipe.run(str(self.img))
        self.assertEqual(result["verdict"]["label_all"], ["场景错误"])
        self.assertTrue(result["business"]["suspected"])
        self.assertTrue(result["business"]["depth_insufficient"])
        self.assertEqual(self.post.call_count, 2)
        prompts = [c.kwargs["json"]["messages"][0]["content"] for c in self.post.call_args_list]
        self.assertNotEqual(prompts[0][0], prompts[1][0])
        self.assertEqual(prompts[0][1], prompts[1][1])

    def test_other_label_has_priority(self):
        pipe = batch.E.make_pipeline("after", ["scene_error", "empty_bottle"], business=True)
        self.post.side_effect = [response(dict(scene="other", depth="yes", empty_bottle_count=5)),
                                 response(answer())]
        result = pipe.run(str(self.img))
        self.assertEqual(result["verdict"]["label_main"], "空瓶")
        self.assertTrue(result["business"]["suspected"])

    def test_filtered(self):
        self.prescreen.predict.return_value = dict(status="ok", pass_through=False)
        result = self.pipe.run(str(self.img))
        self.assertEqual(result["business"]["decision"], "filtered")
        self.post.assert_not_called()

    def test_compare_does_not_use_second_pass(self):
        self.post.return_value = response(dict(scene="other"))
        for arm in ("before", "after"):
            result = batch.E.make_pipeline(arm, ["scene_error"]).run(str(self.img))
            self.assertEqual(result["business"]["decision"], "disabled")
        self.assertEqual(self.post.call_count, 2)

    def test_timeout_keeps_visual_result(self):
        self.post.side_effect = [response(dict(scene="other")), TimeoutError("timeout")]
        row = batch._one(self.pipe, self.img)
        self.assertEqual(row["链路结论"], "场景错误")
        self.assertEqual(row["稽查结论"], "处理失败")
        self.assertIn("beverage:error", row["降级环节"])
        self.assertEqual(row["是否进入稽查名单"], "否")

    def test_batch_and_eval(self):
        for i in range(1, 5):
            (self.root / f"sample{i}.jpg").write_bytes(self.img.read_bytes())
        (self.root / "z.jpg").write_bytes(b"broken")
        self.post.side_effect = [
            response(dict(scene="other")), response(answer()),
            response(dict(scene="table", depth="no")), response(answer("yes")),
            response(dict(scene="drink_freezer", depth="no")),
            response(dict(scene="other")), response(answer("unknown")),
            response(dict(scene="table", depth="no")), response(answer())]
        with patch.object(batch.E, "head_categories", return_value=["scene_error"]), \
             patch.object(sys, "argv", ["batch_predict", "--image-dir", str(self.root), "--skip-before"]):
            self.assertEqual(batch.main(), 0)
        self.assertEqual(self.post.call_count, 9)
        out = self.root / "predictions.csv"
        suspects = self.root / "predictions_suspected.csv"
        rows = eval_business.read_rows(out, "人工判定")
        self.assertEqual(len(rows), 6)
        self.assertEqual(list(eval_business.read_rows(suspects)), ["sample.jpg", "sample4.jpg"])
        self.assertEqual(rows["sample1.jpg"]["有其他品牌饮料"], "是")
        self.assertEqual(rows["sample3.jpg"]["稽查结论"], "待人工复核")
        self.assertEqual(rows["z.jpg"]["稽查结论"], "处理失败")
        blank = eval_business.evaluate(out)
        self.assertIsNone(blank["已复核名单精确率"])
        self.assertIsNone(blank["已知摆拍保留率"])
        rows["sample.jpg"]["人工判定"] = "摆拍"
        rows["sample1.jpg"]["人工判定"] = "摆拍"
        rows["sample4.jpg"]["人工判定"] = "非摆拍"
        batch.write_results(list(rows.values()), out, suspects)
        report = eval_business.evaluate(out)
        self.assertEqual(report["已复核名单精确率"], 0.5)
        self.assertEqual(report["已知摆拍保留率"], 0.5)
        self.assertFalse(report["已复核名单精确率达到60%"])
        self.assertIsNone(eval_business.evaluate(out, suspects)["已知摆拍保留率"])
        batch.write_results([rows["sample1.jpg"]], out, suspects)
        self.assertEqual(eval_business.read_rows(suspects, "稽查结论"), {})
        with self.assertRaises(ValueError):
            batch.write_results([rows["sample1.jpg"]] * 2, out, suspects)
            eval_business.evaluate(out)


if __name__ == "__main__":
    unittest.main()
