"""Automated tests for Zhihuishu OCS AI Answerer."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from config import AppSettings, SettingsStore
from intervention import InterventionManager
from solver import DeepSeekSolver, normalize_question_type, parse_options
from storage import RecordStore, compute_question_hash


def make_mock_transport(reply_payload: dict) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=reply_payload)

    return httpx.MockTransport(handler)


class TestNormalizationAndHash(unittest.TestCase):
    def test_type_normalization(self) -> None:
        self.assertEqual(normalize_question_type("single"), "single")
        self.assertEqual(normalize_question_type("单选题"), "single")
        self.assertEqual(normalize_question_type("multiple"), "multiple")
        self.assertEqual(normalize_question_type("多选题"), "multiple")
        self.assertEqual(normalize_question_type("judgement"), "judgement")
        self.assertEqual(normalize_question_type("判断题"), "judgement")
        self.assertEqual(normalize_question_type("completion"), "completion")

    def test_parse_options_strips_letter_prefix(self) -> None:
        raw = "A. 将n个结点排序\nB、删除第i个结点\nC) 插入结点\nD. 访问第i个结点"
        parsed = parse_options(raw)
        self.assertEqual(
            parsed,
            ["将n个结点排序", "删除第i个结点", "插入结点", "访问第i个结点"],
        )

    def test_parse_options_drops_standalone_label_lines(self) -> None:
        raw = "A.\nABDCEF\nB.\nDBAECF\nC.\nDABECF\nD.\nDBEFCA"
        self.assertEqual(
            parse_options(raw),
            ["ABDCEF", "DBAECF", "DABECF", "DBEFCA"],
        )

    def test_hash_ignores_option_order(self) -> None:
        h1 = compute_question_hash("single", "顺序表O(1)操作", ["选项1", "选项2"])
        h2 = compute_question_hash("single", "顺序表O(1)操作", ["选项2", "选项1"])
        self.assertEqual(h1, h2)


class TestSolver(unittest.TestCase):
    def test_single_choice_with_delay(self) -> None:
        slept: list[float] = []
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "selected_indices": [3],
                                "answer_text": "",
                                "confidence": 0.96,
                                "uncertain": False,
                                "uncertainty_reason": "",
                                "explanation": "顺序表支持随机访问，时间复杂度为 O(1)。",
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }
        solver = DeepSeekSolver(
            transport=make_mock_transport(payload),
            sleep_fn=lambda s: slept.append(s),
        )
        settings = AppSettings(
            deepseek_api_key="sk-test-1234",
            min_delay_seconds=3.0,
            max_delay_seconds=4.0,
            confidence_threshold=0.78,
        )
        res = solver.solve(
            title="在n个结点的顺序表中，算法的时间复杂度是O(1)的操作是：",
            q_type="single",
            options=["排序", "删除", "插入", "访问第i个结点"],
            settings=settings,
            enforce_delay=True,
        )
        self.assertFalse(res.uncertain)
        self.assertEqual(res.answer, "访问第i个结点")
        self.assertEqual(res.selected_indices, [3])
        self.assertTrue(len(slept) == 1 and slept[0] >= 2.0)

    def test_multiple_choice_joins_with_hash(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "selected_indices": [0, 2],
                                "answer_text": "",
                                "confidence": 0.91,
                                "uncertain": False,
                                "uncertainty_reason": "",
                                "explanation": "A和C正确",
                            }
                        )
                    }
                }
            ]
        }
        solver = DeepSeekSolver(transport=make_mock_transport(payload), sleep_fn=lambda _: None)
        settings = AppSettings(
            deepseek_api_key="sk-test-1234",
            min_delay_seconds=0.0,
            max_delay_seconds=0.0,
        )
        res = solver.solve(
            title="线性表的链式存储特点包括",
            q_type="multiple",
            options=["不要求连续存储", "可随机访问", "插入删除不移动元素"],
            settings=settings,
            enforce_delay=False,
        )
        self.assertEqual(res.answer, "不要求连续存储#插入删除不移动元素")

    def test_v4_thinking_mode_payload_and_fenced_json(self) -> None:
        captured_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "先分析条件是否充分...",
                                "content": "```json\n"
                                + json.dumps(
                                    {
                                        "selected_indices": [1],
                                        "answer_text": "",
                                        "confidence": 0.55,
                                        "uncertain": False,
                                        "uncertainty_reason": "",
                                        "explanation": "存在歧义",
                                    }
                                )
                                + "\n```",
                            }
                        }
                    ]
                },
            )

        solver = DeepSeekSolver(
            transport=httpx.MockTransport(handler), sleep_fn=lambda _: None
        )
        settings = AppSettings(
            deepseek_api_key="sk-test-1234",
            deepseek_model="deepseek-v4-pro",
            thinking_mode="enabled",
            confidence_threshold=0.78,
        )
        res = solver.solve(
            title="模糊题干",
            q_type="single",
            options=["甲", "乙"],
            settings=settings,
            enforce_delay=False,
        )
        self.assertTrue(res.uncertain)
        self.assertIn("[深度思考]", res.explanation)
        self.assertEqual(captured_payloads[0]["model"], "deepseek-v4-pro")
        self.assertEqual(captured_payloads[0]["thinking"], {"type": "enabled"})
        self.assertNotIn("temperature", captured_payloads[0])

        # Non-thinking mode should pass thinking.type=disabled and temperature
        non_thinking = settings.model_copy(
            update={"deepseek_model": "deepseek-flash", "thinking_mode": "disabled"}
        )
        solver.solve(
            title="模糊题干",
            q_type="single",
            options=["甲", "乙"],
            settings=non_thinking,
            enforce_delay=False,
        )
        self.assertEqual(captured_payloads[1]["model"], "deepseek-flash")
        self.assertEqual(captured_payloads[1]["thinking"], {"type": "disabled"})
        self.assertEqual(captured_payloads[1]["temperature"], 0.1)


class TestFlaskApp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self.tmp.name)
        self.settings_store = SettingsStore(path=tmp_path / "settings.json")
        self.settings_store.update(
            {
                "deepseek_api_key": "sk-test-abcdef1234",
                "min_delay_seconds": 0.0,
                "max_delay_seconds": 0.0,
                "confidence_threshold": 0.78,
                "uncertain_mode": "skip_and_flag",
            }
        )
        self.record_store = RecordStore(db_path=tmp_path / "records.db")
        self.intervention = InterventionManager()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_search_and_cache_and_export(self) -> None:
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "selected_indices": [1],
                                        "confidence": 0.94,
                                        "uncertain": False,
                                        "explanation": "栈是后进先出",
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        solver = DeepSeekSolver(
            transport=httpx.MockTransport(handler), sleep_fn=lambda _: None
        )
        app = create_app(
            settings_store=self.settings_store,
            record_store=self.record_store,
            solver=solver,
            intervention=self.intervention,
        )
        client = app.test_client()

        resp1 = client.post(
            "/api/search",
            json={
                "title": "栈的特点是什么？",
                "type": "single",
                "options": "A. 先进先出\nB. 后进先出",
            },
        )
        data1 = resp1.get_json()
        self.assertEqual(data1["code"], 1)
        self.assertEqual(data1["answer"], "后进先出")
        self.assertEqual(call_count, 1)

        # Reordered options should hit cache without calling DeepSeek again
        resp2 = client.post(
            "/api/search",
            json={
                "title": "栈的特点是什么？",
                "type": "single",
                "options": "A. 后进先出\nB. 先进先出",
            },
        )
        data2 = resp2.get_json()
        self.assertEqual(data2["code"], 1)
        self.assertEqual(data2["answer"], "后进先出")
        self.assertTrue(data2["from_cache"])
        self.assertEqual(call_count, 1)
        # A cached copy in a new session must remap indices to the new option order.
        resp3 = client.post(
            "/api/search",
            json={
                "title": "栈的特点是什么？",
                "type": "single",
                "options": "A. 后进先出\nB. 先进先出",
                "session_id": "cache-remap-session",
            },
        )
        self.assertEqual(resp3.get_json()["code"], 1)
        cached_records = [r for r in self.record_store.list_records() if r["from_cache"]]
        self.assertEqual(len(cached_records), 1)
        self.assertEqual(cached_records[0]["ai_selected_indices"], [0])
        self.assertEqual(cached_records[0]["provider"], "deepseek")
        self.assertEqual(call_count, 1)

        # Settings mask check
        s_resp = client.get("/api/settings").get_json()
        self.assertTrue(s_resp["has_api_key"])
        self.assertEqual(s_resp["deepseek_api_key"], "__KEEP__")
        self.assertIn("****", s_resp["deepseek_api_key_masked"])

        # Markdown export check
        md_resp = client.get("/api/export/markdown")
        self.assertEqual(md_resp.status_code, 200)
        self.assertIn("栈的特点是什么？", md_resp.get_data(as_text=True))

    def test_wait_human_intervention_flow(self) -> None:
        self.settings_store.update(
            {"uncertain_mode": "wait_human", "human_wait_timeout_seconds": 10}
        )
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "selected_indices": [0],
                                "confidence": 0.45,
                                "uncertain": True,
                                "uncertainty_reason": "缺少题图",
                                "explanation": "不确定",
                            }
                        )
                    }
                }
            ]
        }
        solver = DeepSeekSolver(
            transport=make_mock_transport(payload), sleep_fn=lambda _: None
        )
        app = create_app(
            settings_store=self.settings_store,
            record_store=self.record_store,
            solver=solver,
            intervention=self.intervention,
        )
        client = app.test_client()

        result_holder: dict = {}

        def run_search() -> None:
            resp = client.post(
                "/api/search",
                json={
                    "title": "如图，该二叉树前序遍历是？",
                    "type": "single",
                    "options": "A. ABDE\nB. DBCA",
                },
            )
            result_holder["data"] = resp.get_json()

        t = threading.Thread(target=run_search, daemon=True)
        t.start()

        # Poll until pending record appears
        pending_id = None
        for _ in range(50):
            recs = client.get("/api/records?status=waiting_human").get_json()["records"]
            if recs:
                pending_id = recs[0]["id"]
                break
            threading.Event().wait(0.05)

        self.assertIsNotNone(pending_id)
        resolve_resp = client.post(
            f"/api/records/{pending_id}/resolve",
            json={"action": "confirm", "answer": "DBCA"},
        )
        self.assertTrue(resolve_resp.get_json()["woke_up_ocs"])
        t.join(timeout=3.0)
        self.assertEqual(result_holder["data"]["code"], 1)
        self.assertEqual(result_holder["data"]["answer"], "DBCA")
        self.assertTrue(result_holder["data"]["human_confirmed"])


if __name__ == "__main__":
    unittest.main()
