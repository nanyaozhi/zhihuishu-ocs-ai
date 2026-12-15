"""多服务商、配置迁移和缓存隔离的离线测试。"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from config import AppSettings, SettingsStore
from providers import build_chat_request, get_provider, get_provider_catalog
from solver import DeepSeekSolver
from storage import RecordStore


def answer_payload(index: int = 0) -> dict:
    return {
        "selected_indices": [index],
        "answer_text": "",
        "confidence": 0.95,
        "uncertain": False,
        "uncertainty_reason": "",
        "explanation": "测试解析",
    }


def chat_payload(index: int = 0, reasoning: str = "") -> dict:
    message = {"content": json.dumps(answer_payload(index), ensure_ascii=False)}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {"choices": [{"message": message}]}


def settings_for(provider_id: str, model: str | None = None) -> AppSettings:
    provider = get_provider(provider_id)
    return AppSettings(
        api_provider=provider_id,
        providers={
            provider_id: {
                "api_key": f"{provider_id}-test-key",
                "base_url": provider.default_base_url,
                "model": model or provider.default_model,
            }
        },
        min_delay_seconds=0,
        max_delay_seconds=0,
    )


class TestProviderAdapters(unittest.TestCase):
    def test_current_model_catalog(self) -> None:
        catalog = {item["id"]: item for item in get_provider_catalog()}
        self.assertEqual(set(catalog), {"deepseek", "qwen", "glm", "mimo"})
        self.assertIn("1214", catalog["deepseek"]["models"][0]["label"])
        self.assertEqual(catalog["deepseek"]["models"][0]["id"], "deepseek-flash")
        self.assertTrue(
            {"qwen4-max", "qwen3.7-plus", "qwen3.8-flash"}.issubset(
                {model["id"] for model in catalog["qwen"]["models"]}
            )
        )
        self.assertTrue(
            {"glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx"}.issubset(
                {model["id"] for model in catalog["glm"]["models"]}
            )
        )
        self.assertEqual(
            {model["id"] for model in catalog["mimo"]["models"]},
            {"mimo-v2.6-pro", "mimo-v2.6-flash", "mimo-v2.6-pro-ultraspeed"},
        )

    def test_deepseek_thinking_effort_and_non_thinking_payload(self) -> None:
        url, payload, _ = build_chat_request(
            "deepseek", "https://api.deepseek.com", "deepseek-flash", [], "enabled", "max"
        )
        self.assertEqual(url, "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(payload["thinking"], {"type": "enabled"})
        self.assertEqual(payload["reasoning_effort"], "max")
        self.assertEqual(payload["response_format"], {"type": "json_object"})

        _, non_thinking, _ = build_chat_request(
            "deepseek", "https://api.deepseek.com/v1", "deepseek-flash", [], "disabled"
        )
        self.assertEqual(non_thinking["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", non_thinking)
        self.assertEqual(non_thinking["temperature"], 0.1)

    def test_qwen_uses_enable_thinking(self) -> None:
        url, payload, _ = build_chat_request(
            "qwen",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "qwen3.7-plus",
            [],
            "enabled",
        )
        self.assertEqual(
            url, "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        )
        self.assertTrue(payload["enable_thinking"])
        self.assertNotIn("thinking", payload)

    def test_glm_forced_thinking_cannot_be_disabled(self) -> None:
        _, payload, _ = build_chat_request(
            "glm",
            "https://open.bigmodel.cn/api/paas/v4",
            "glm-5.4",
            [],
            "disabled",
        )
        self.assertEqual(payload["thinking"], {"type": "enabled"})

    def test_mimo_sse_stream_and_reasoning(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["payload"] = json.loads(request.content)
            answer = json.dumps(answer_payload(1), ensure_ascii=False)
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "逐步分析"}}]},
                {"choices": [{"delta": {"content": answer[:12]}}]},
                {"choices": [{"delta": {"content": answer[12:]}}]},
                {"choices": []},
            ]
            body = "".join(
                f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks
            )
            return httpx.Response(200, text=body + "data: [DONE]\n\n")

        solver = DeepSeekSolver(
            transport=httpx.MockTransport(handler), sleep_fn=lambda _: None
        )
        result = solver.solve(
            title="测试题",
            q_type="single",
            options=["甲", "乙"],
            settings=settings_for("mimo"),
            enforce_delay=False,
        )
        self.assertEqual(result.answer, "乙")
        self.assertIn("逐步分析", result.explanation)
        self.assertEqual(result.error_type, "")
        self.assertTrue(captured["payload"]["stream"])
        self.assertNotIn("response_format", captured["payload"])
        self.assertEqual(captured["url"], "https://api.xiaomimimo.com/v1/chat/completions")

    def test_http_errors_have_specific_types(self) -> None:
        for status, error_type in ((401, "auth"), (429, "rate_limit"), (504, "http")):
            with self.subTest(status=status):
                solver = DeepSeekSolver(
                    transport=httpx.MockTransport(
                        lambda _request: httpx.Response(status, text="test failure")
                    ),
                    sleep_fn=lambda _: None,
                )
                result = solver.solve(
                    title="测试题",
                    q_type="single",
                    options=["甲"],
                    settings=settings_for("deepseek"),
                    enforce_delay=False,
                )
                self.assertEqual(result.error_type, error_type)
                self.assertEqual(result.answer, "")

    def test_online_model_list(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "GET")
            self.assertEqual(
                str(request.url),
                "https://dashscope.aliyuncs.com/compatible-mode/v1/models",
            )
            return httpx.Response(
                200,
                json={"data": [{"id": "qwen-new"}, {"id": "qwen-new"}, {"id": "qwen4-max"}]},
            )

        solver = DeepSeekSolver(
            transport=httpx.MockTransport(handler), sleep_fn=lambda _: None
        )
        self.assertEqual(solver.list_models(settings_for("qwen")), ["qwen-new", "qwen4-max"])


class TestProviderSettingsAndStorage(unittest.TestCase):
    def test_legacy_config_migration_and_provider_separation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "deepseek_api_key": "deepseek-secret",
                        "deepseek_model": "deepseek-chat",
                        "thinking_mode": "enabled",
                    }
                ),
                encoding="utf-8",
            )
            store = SettingsStore(path)
            self.assertEqual(store.get().deepseek_model, "deepseek-flash")
            store.update(
                {"api_provider": "qwen", "api_key": "qwen-secret", "model": "qwen4-max"}
            )
            store.update({"api_provider": "deepseek"})
            settings = store.get()
            self.assertEqual(settings.api_key, "deepseek-secret")
            self.assertEqual(settings.connection_for("qwen").api_key, "qwen-secret")
            public = store.public()
            self.assertNotIn("deepseek-secret", str(public))
            self.assertNotIn("qwen-secret", str(public))

    def test_legacy_reasoner_migration_enables_thinking(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(
                json.dumps({"deepseek_model": "deepseek-reasoner"}), encoding="utf-8"
            )
            settings = SettingsStore(path).get()
            self.assertEqual(settings.deepseek_model, "deepseek-v4-pro")
            self.assertEqual(settings.thinking_mode, "enabled")

    def test_cache_isolated_by_provider_model_and_course(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = RecordStore(Path(directory) / "records.db")
            for provider, model, hint in (
                ("deepseek", "deepseek-flash", ""),
                ("qwen", "qwen4-max", "数学"),
            ):
                store.create_record(
                    session_id="default",
                    question_hash="same-hash",
                    title="测试题",
                    q_type="single",
                    options=["甲"],
                    ai_answer=provider,
                    ai_selected_indices=[0],
                    confidence=0.9,
                    uncertain=False,
                    uncertainty_reason="",
                    reasoning="",
                    status="answered",
                    model=model,
                    provider=provider,
                    course_hint=hint,
                    elapsed_ms=0,
                )
            self.assertEqual(
                store.find_cached_answer(
                    "same-hash", provider="qwen", model="qwen4-max", course_hint="数学"
                )["ai_answer"],
                "qwen",
            )
            self.assertIsNone(
                store.find_cached_answer(
                    "same-hash", provider="qwen", model="qwen4-max", course_hint="物理"
                )
            )

    def test_old_database_adds_provider_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.db"
            connection = sqlite3.connect(path)
            try:
                connection.execute(
                    """
                    CREATE TABLE question_records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        question_hash TEXT NOT NULL,
                        title TEXT NOT NULL,
                        q_type TEXT NOT NULL,
                        options_json TEXT NOT NULL,
                        ai_answer TEXT NOT NULL,
                        ai_selected_indices_json TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        uncertain INTEGER NOT NULL,
                        uncertainty_reason TEXT NOT NULL DEFAULT '',
                        reasoning TEXT NOT NULL,
                        status TEXT NOT NULL,
                        human_answer TEXT NOT NULL DEFAULT '',
                        reviewed INTEGER NOT NULL DEFAULT 0,
                        model TEXT NOT NULL DEFAULT '',
                        elapsed_ms INTEGER NOT NULL DEFAULT 0,
                        from_cache INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                connection.commit()
            finally:
                connection.close()
            RecordStore(path)
            connection = sqlite3.connect(path)
            try:
                columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(question_records)")
                }
            finally:
                connection.close()
            self.assertIn("provider", columns)
            self.assertIn("course_hint", columns)
            self.assertIn("prompt_title", columns)
            self.assertIn("prompt_options_json", columns)
            self.assertIn("images_json", columns)


class TestProviderFlaskEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.settings = SettingsStore(root / "settings.json")
        self.settings.update(
            {
                "api_provider": "qwen",
                "api_key": "qwen-test-key",
                "uncertain_mode": "wait_human",
                "min_delay_seconds": 0,
                "max_delay_seconds": 0,
            }
        )
        self.records = RecordStore(root / "records.db")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def make_app(self, solver: DeepSeekSolver):
        return create_app(
            settings_store=self.settings,
            record_store=self.records,
            solver=solver,
        ).test_client()

    def test_catalog_and_online_models_endpoints(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": [{"id": "qwen-online-model"}]})

        client = self.make_app(
            DeepSeekSolver(transport=httpx.MockTransport(handler), sleep_fn=lambda _: None)
        )
        providers = client.get("/api/providers").get_json()["providers"]
        self.assertEqual(len(providers), 4)
        response = client.post("/api/models", json={"api_provider": "qwen"})
        data = response.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["online_count"], 1)
        self.assertIn("qwen-online-model", {model["id"] for model in data["models"]})

    def test_auth_failure_does_not_wait_for_human(self) -> None:
        solver = DeepSeekSolver(
            transport=httpx.MockTransport(lambda _request: httpx.Response(401, text="bad key")),
            sleep_fn=lambda _: None,
        )
        client = self.make_app(solver)
        response = client.post(
            "/api/search",
            json={"title": "测试题", "type": "single", "options": "A. 甲\nB. 乙"},
        )
        data = response.get_json()
        self.assertEqual(data["code"], 0)
        self.assertEqual(data["error_type"], "auth")
        self.assertEqual(self.records.list_records()[0]["status"], "skipped_uncertain")

    def test_reask_uses_selected_provider_and_clears_old_human_answer(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, json=chat_payload(index=1))

        record = self.records.create_record(
            session_id="default",
            question_hash="hash",
            title="测试题",
            q_type="single",
            options=["甲", "乙"],
            ai_answer="甲",
            ai_selected_indices=[0],
            confidence=0.8,
            uncertain=False,
            uncertainty_reason="",
            reasoning="旧解析",
            status="human_confirmed",
            human_answer="甲",
            model="deepseek-flash",
            elapsed_ms=1,
        )
        client = self.make_app(
            DeepSeekSolver(transport=httpx.MockTransport(handler), sleep_fn=lambda _: None)
        )
        response = client.post(
            f"/api/records/{record['id']}/reask",
            json={"api_provider": "qwen", "model": "qwen4-max", "thinking_mode": "enabled"},
        )
        data = response.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["record"]["provider"], "qwen")
        self.assertEqual(data["record"]["effective_answer"], "乙")
        self.assertEqual(data["record"]["human_answer"], "")
        self.assertTrue(captured["enable_thinking"])


if __name__ == "__main__":
    unittest.main()