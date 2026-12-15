"""OCS 图片题、视觉请求、媒体存储与图片缓存测试。"""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import build_ocs_wrapper_config, create_app
from config import SettingsStore
from media import (
    ImageValidationError,
    build_image_cache_parts,
    has_missing_images,
    parse_image_payload,
)
from solver import DeepSeekSolver
from storage import RecordStore


def png_data_url(payload: bytes = b"image-data") -> str:
    raw = b"\x89PNG\r\n\x1a\n" + payload
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def answer_body(index: int = 1) -> dict:
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "selected_indices": [index],
                            "confidence": 0.94,
                            "uncertain": False,
                            "explanation": "已读取图片内容",
                        },
                        ensure_ascii=False,
                    )
                }
            }
        ]
    }


class TestMediaValidation(unittest.TestCase):
    def test_supported_image_formats(self) -> None:
        images = parse_image_payload(
            [
                png_data_url(),
                "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xffdata").decode(),
                "data:image/webp;base64,"
                + base64.b64encode(b"RIFF1234WEBPdata").decode(),
            ]
        )
        self.assertEqual(
            [image.mime for image in images],
            ["image/png", "image/jpeg", "image/webp"],
        )
        self.assertEqual(
            [image.extension for image in images], ["png", "jpg", "webp"]
        )
        self.assertEqual(parse_image_payload([images[0].data_url])[0].data, images[0].data)

    def test_invalid_images_are_rejected(self) -> None:
        values = (
            "not-a-list",
            ["https://example.com/image.png"],
            ["data:image/png;base64,%%%%"],
            ["data:image/png;base64," + base64.b64encode(b"not-png").decode()],
            [png_data_url()] * 5,
        )
        for value in values:
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(ImageValidationError):
                    parse_image_payload(value)

    def test_missing_image_detection_and_cache_parts(self) -> None:
        first = parse_image_payload([png_data_url(b"first")])[0]
        second = parse_image_payload([png_data_url(b"second")])[0]
        self.assertTrue(
            has_missing_images(
                "看https://example.com/a.png", [], "看https://example.com/a.png", [], 0
            )
        )
        self.assertFalse(has_missing_images("原题", [], "看[图片1]", [], 1))
        first_title, _ = build_image_cache_parts("看[图片1]", [], [first])
        second_title, _ = build_image_cache_parts("看[图片1]", [], [second])
        self.assertNotEqual(first_title, second_title)
        self.assertIn(first.sha256, first_title)

    def test_glm_text_models_do_not_declare_vision(self) -> None:
        from providers import get_provider

        provider = get_provider("glm")
        self.assertFalse(provider.model_for("glm-5.3").vision)
        self.assertFalse(provider.model_for("glm-4.7-flash").vision)
        self.assertTrue(provider.model_for("glm-5.4").vision)
        self.assertTrue(provider.model_for("glm-5.3-flash").vision)

    def test_ocs_config_declares_native_image_fields(self) -> None:
        config = build_ocs_wrapper_config()[0]
        self.assertIn("env.images", config["data"]["images"]["handler"])
        self.assertIn(
            "suggestion_title", config["data"]["suggestion_title"]["handler"]
        )
        self.assertIn(
            "suggestion_options", config["data"]["suggestion_options"]["handler"]
        )
        static_config = json.loads(
            (ROOT_DIR / "ocs_answerer_config.json").read_text(encoding="utf-8")
        )[0]
        self.assertIn("images", static_config["data"])


class TestMediaApi(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.settings = SettingsStore(root / "settings.json")
        self.settings.update(
            {
                "deepseek_api_key": "media-test-key",
                "min_delay_seconds": 0,
                "max_delay_seconds": 0,
                "uncertain_mode": "skip_and_flag",
            }
        )
        self.records = RecordStore(root / "records.db")
        self.requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(json.loads(request.content))
            return httpx.Response(200, json=answer_body())

        self.solver = DeepSeekSolver(
            transport=httpx.MockTransport(handler), sleep_fn=lambda _: None
        )
        self.client = create_app(
            settings_store=self.settings,
            record_store=self.records,
            solver=self.solver,
        ).test_client()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def payload(
        self,
        image: str,
        *,
        options: str = "A. 甲\nB. 乙",
        suggestion_options: str | None = None,
        session_id: str = "default",
    ) -> dict:
        return {
            "title": "原题 https://example.com/image.png",
            "suggestion_title": "观察[图片1]并选择正确答案",
            "type": "single",
            "options": options,
            "suggestion_options": suggestion_options or options,
            "images": [image],
            "session_id": session_id,
        }

    def test_image_search_media_and_reask(self) -> None:
        data_url = png_data_url(b"search-and-reask")
        response = self.client.post("/api/search", json=self.payload(data_url))
        body = response.get_json()
        self.assertEqual(body["code"], 1)
        record = self.records.get_record(body["record_id"])
        self.assertEqual(record["image_count"], 1)
        self.assertEqual(record["prompt_title"], "观察[图片1]并选择正确答案")
        content = self.requests[0]["messages"][1]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[1]["image_url"]["url"], data_url)

        media = self.client.get("/api/media/" + record["images"][0]["file"])
        self.assertEqual(media.status_code, 200)
        self.assertEqual(media.data, parse_image_payload([data_url])[0].data)
        media.close()

        reask = self.client.post(f"/api/records/{record['id']}/reask", json={})
        self.assertTrue(reask.get_json()["ok"])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(
            self.requests[1]["messages"][1]["content"][1]["image_url"]["url"],
            data_url,
        )

    def test_missing_or_invalid_image_never_calls_ai(self) -> None:
        missing = self.client.post(
            "/api/search",
            json={
                "title": "原题 https://example.com/image.png",
                "type": "single",
                "options": "A. 甲",
            },
        )
        self.assertEqual(missing.get_json()["error_type"], "image_missing")
        invalid = self.client.post(
            "/api/search",
            json={
                "title": "普通题",
                "type": "single",
                "options": "A. 甲",
                "images": ["https://example.com/image.png"],
            },
        )
        self.assertEqual(invalid.get_json()["error_type"], "image_invalid")
        self.assertEqual(len(self.requests), 0)

    def test_non_vision_model_is_rejected(self) -> None:
        self.settings.update({"deepseek_model": "custom-text-model"})
        response = self.client.post(
            "/api/search", json=self.payload(png_data_url(b"non-vision"))
        )
        self.assertEqual(response.get_json()["error_type"], "vision_unsupported")
        self.assertEqual(len(self.requests), 0)

    def test_cache_distinguishes_images_and_remaps_reordered_options(self) -> None:
        first_image = png_data_url(b"first-image")
        second_image = png_data_url(b"second-image")
        first = self.client.post("/api/search", json=self.payload(first_image))
        self.assertFalse(first.get_json().get("from_cache", False))
        second = self.client.post("/api/search", json=self.payload(second_image))
        self.assertFalse(second.get_json().get("from_cache", False))
        self.assertEqual(len(self.requests), 2)

        reordered = self.client.post(
            "/api/search",
            json=self.payload(
                first_image,
                options="A. 乙\nB. 甲",
                suggestion_options="A. 乙\nB. 甲",
                session_id="another-session",
            ),
        )
        body = reordered.get_json()
        self.assertTrue(body["from_cache"])
        self.assertEqual(body["answer"], "乙")
        self.assertEqual(len(self.requests), 2)
        cached = [
            record
            for record in self.records.list_records(session_id="another-session")
            if record["from_cache"]
        ][0]
        self.assertEqual(cached["ai_selected_indices"], [0])
        self.assertEqual(cached["image_count"], 1)

    def test_media_path_traversal_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.records.get_media_path("../private.png")


if __name__ == "__main__":
    unittest.main()