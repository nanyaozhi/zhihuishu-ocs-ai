"""Flask server for OCS AnswererWrapper API and local Web Review Dashboard."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_from_directory

from config import SettingsStore, mask_secret
from intervention import InterventionManager
from media import (
    ImageValidationError,
    build_image_cache_parts,
    has_missing_images,
    parse_image_payload,
)
from providers import get_provider, get_provider_catalog, models_with_updates
from solver import (
    AIProviderError,
    AISolver,
    match_answer_indices,
    normalize_question_type,
    parse_options,
)
from storage import RecordStore, compute_question_hash

WEB_DIR = Path(__file__).resolve().parent / "web"


def build_ocs_wrapper_config(host: str = "127.0.0.1", port: int = 8765) -> list[dict[str, Any]]:
    """Return the AnswererWrapper JSON config for OCS v5.x."""
    return [
        {
            "name": "多模型 AI 本地核对题库",
            "homepage": f"http://{host}:{port}",
            "url": f"http://{host}:{port}/api/search",
            "method": "post",
            "type": "GM_xmlhttpRequest",
            "contentType": "json",
            "headers": {"Content-Type": "application/json"},
            "data": {
                "title": "${title}",
                "type": "${type}",
                "options": "${options}",
                "suggestion_title": {
                    "handler": "return (env)=> env.suggestion_title || env.title"
                },
                "suggestion_options": {
                    "handler": "return (env)=> env.suggestion_options || env.options"
                },
                "images": {
                    "handler": "return (env)=> Array.isArray(env.images) ? env.images : []"
                },
            },
            "handler": (
                "return (res) => (res && res.code === 1 && res.answer) "
                "? [res.question, res.answer] : undefined"
            ),
        }
    ]


def create_app(
    *,
    settings_store: SettingsStore | None = None,
    record_store: RecordStore | None = None,
    solver: AISolver | None = None,
    intervention: InterventionManager | None = None,
) -> Flask:
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
    settings_store = settings_store or SettingsStore()
    record_store = record_store or RecordStore()
    solver = solver or AISolver()
    intervention = intervention or InterventionManager()

    @app.after_request
    def _add_cors_headers(resp: Response) -> Response:
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        return resp

    @app.route("/")
    def index() -> Response:
        return send_from_directory(WEB_DIR, "index.html")

    @app.route("/api/health", methods=["GET"])
    def health() -> Response:
        settings = settings_store.get()
        return jsonify(
            {
                "ok": True,
                "provider": settings.api_provider,
                "provider_label": settings.provider_spec.label,
                "model": settings.model,
                "thinking_mode": settings.thinking_mode,
                "reasoning_effort": settings.reasoning_effort,
                "has_api_key": bool(settings.api_key),
                "pending_interventions": intervention.list_pending_ids(),
            }
        )

    @app.route("/api/ocs-config", methods=["GET"])
    def ocs_config() -> Response:
        settings = settings_store.get()
        host = "127.0.0.1" if settings.host == "0.0.0.0" else settings.host
        return jsonify(build_ocs_wrapper_config(host=host, port=settings.port))

    @app.route("/api/providers", methods=["GET"])
    def providers_endpoint() -> Response:
        return jsonify({"providers": get_provider_catalog()})

    @app.route("/api/models", methods=["POST"])
    def models_endpoint() -> Response:
        payload = request.get_json(silent=True) or {}
        provider_id = str(payload.get("api_provider") or "").strip() or None
        settings = settings_store.get()
        try:
            model_ids = solver.list_models(settings, provider_override=provider_id)
            actual_provider = provider_id or settings.api_provider
            return jsonify(
                {
                    "ok": True,
                    "provider": get_provider(actual_provider).id,
                    "models": models_with_updates(actual_provider, model_ids),
                    "online_count": len(model_ids),
                }
            )
        except (AIProviderError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    def settings_data() -> dict[str, Any]:
        settings = settings_store.get()
        data = settings.to_public_dict()
        data["has_api_key"] = bool(settings.api_key)
        data["api_key_masked"] = mask_secret(settings.api_key)
        data["deepseek_api_key"] = "__KEEP__" if settings.deepseek_api_key else ""
        data["deepseek_api_key_masked"] = mask_secret(settings.deepseek_api_key)
        return data

    @app.route("/api/settings", methods=["GET", "POST"])
    def settings_endpoint() -> Response:
        if request.method == "GET":
            return jsonify(settings_data())

        payload = request.get_json(silent=True) or {}
        try:
            settings_store.update(payload)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        return jsonify({"ok": True, "settings": settings_data()})

    @app.route("/api/test-connection", methods=["POST"])
    def test_connection() -> Response:
        settings = settings_store.get()
        test_settings = settings.model_copy(
            update={"min_delay_seconds": 0.0, "max_delay_seconds": 0.0}
        )
        res = solver.solve(
            title="1 + 1 = ?",
            q_type="single",
            options=["1", "2", "3", "4"],
            settings=test_settings,
            enforce_delay=False,
        )
        if res.error:
            return jsonify({"ok": False, "error": res.uncertainty_reason}), 400
        return jsonify(
            {
                "ok": True,
                "model": res.model,
                "answer": res.answer,
                "elapsed_ms": res.elapsed_ms,
            }
        )

    @app.route("/api/search", methods=["GET", "POST", "OPTIONS"])
    def api_search() -> Response:
        if request.method == "OPTIONS":
            return jsonify({"ok": True})

        if request.method == "POST":
            payload = request.get_json(silent=True) or request.form.to_dict() or {}
        else:
            payload = request.args.to_dict()

        title = str(payload.get("title") or payload.get("question") or "").strip()
        if not title:
            return jsonify({"code": 0, "question": "", "answer": "", "reason": "empty_title"})

        q_type = normalize_question_type(payload.get("type"))
        options = parse_options(payload.get("options"))
        try:
            attachments = parse_image_payload(payload.get("images"))
        except ImageValidationError as exc:
            return jsonify(
                {
                    "code": 0,
                    "question": title,
                    "answer": "",
                    "reason": str(exc),
                    "error_type": exc.error_type,
                }
            )

        prompt_title = str(payload.get("suggestion_title") or title).strip()
        raw_prompt_options = payload.get("suggestion_options")
        prompt_options = (
            parse_options(raw_prompt_options) if raw_prompt_options is not None else options
        )
        if options and not prompt_options:
            prompt_options = options
        if attachments and len(prompt_options) != len(options):
            return jsonify(
                {
                    "code": 0,
                    "question": title,
                    "answer": "",
                    "reason": "图片选项与原始选项数量不一致，无法安全匹配答案",
                    "error_type": "image_options_mismatch",
                }
            )
        if has_missing_images(
            title, options, prompt_title, prompt_options, len(attachments)
        ):
            return jsonify(
                {
                    "code": 0,
                    "question": title,
                    "answer": "",
                    "reason": "检测到图片但图片数据不完整，请开启 OCS 图片题优化后重试",
                    "error_type": "image_missing",
                }
            )

        settings = settings_store.get()
        session_id = str(payload.get("session_id") or settings.active_session or "default")
        cache_title, cache_options = build_image_cache_parts(
            prompt_title, prompt_options, attachments
        )
        q_hash = compute_question_hash(q_type, cache_title, cache_options)
        image_metadata = record_store.save_images(attachments)

        # Check cache for exact question (regardless of randomized option order)
        if settings.use_cache:
            cached = record_store.find_cached_answer(
                q_hash,
                provider=settings.api_provider,
                model=settings.model,
                course_hint=settings.course_hint,
            )
            if cached:
                t0 = time.monotonic()
                solver.apply_anti_fast_delay(
                    time.monotonic() - t0,
                    settings.min_delay_seconds,
                    settings.max_delay_seconds,
                )
                cached_answer = cached["effective_answer"]
                existing_in_session = [
                    r
                    for r in record_store.list_records(session_id=session_id)
                    if r["question_hash"] == q_hash
                    and r["provider"] == settings.api_provider
                    and r["model"] == settings.model
                    and r["course_hint"] == settings.course_hint
                ]
                cached_indices = match_answer_indices(cached_answer, options)
                if not existing_in_session:
                    record_store.create_record(
                        session_id=session_id,
                        question_hash=q_hash,
                        title=title,
                        q_type=q_type,
                        options=options,
                        prompt_title=prompt_title,
                        prompt_options=prompt_options,
                        images=cached["images"],
                        ai_answer=cached["ai_answer"],
                        ai_selected_indices=cached_indices,
                        confidence=cached["confidence"],
                        uncertain=cached["uncertain"],
                        uncertainty_reason=cached["uncertainty_reason"],
                        reasoning=cached["reasoning"],
                        status=cached["status"],
                        model=cached["model"],
                        provider=settings.api_provider,
                        course_hint=settings.course_hint,
                        elapsed_ms=0,
                        from_cache=True,
                        human_answer=cached["human_answer"],
                    )
                return jsonify(
                    {
                        "code": 1,
                        "question": title,
                        "answer": cached_answer,
                        "confidence": cached["confidence"],
                        "from_cache": True,
                    }
                )

        result = solver.solve(
            title=prompt_title,
            q_type=q_type,
            options=prompt_options,
            settings=settings,
            images=[attachment.data_url for attachment in attachments],
            enforce_delay=True,
        )

        def persist_current_result(status: str) -> dict[str, Any]:
            return record_store.create_record(
                session_id=session_id,
                question_hash=q_hash,
                title=title,
                q_type=q_type,
                options=options,
                prompt_title=prompt_title,
                prompt_options=prompt_options,
                images=image_metadata,
                ai_answer=result.answer,
                ai_selected_indices=result.selected_indices,
                confidence=result.confidence,
                uncertain=result.uncertain,
                uncertainty_reason=result.uncertainty_reason if result.uncertain else "",
                reasoning=result.explanation,
                status=status,
                model=result.model,
                provider=settings.api_provider,
                course_hint=settings.course_hint,
                elapsed_ms=result.elapsed_ms,
            )

        if result.uncertain:
            if settings.uncertain_mode == "wait_human" and not result.error_type:
                rec = persist_current_result("waiting_human")
                intervention.register(rec["id"])
                decision = intervention.wait(
                    rec["id"], timeout=float(settings.human_wait_timeout_seconds)
                )
                if decision.action == "confirm" and decision.answer.strip():
                    record_store.update_record(
                        rec["id"],
                        status="human_confirmed",
                        human_answer=decision.answer.strip(),
                        reviewed=True,
                    )
                    return jsonify(
                        {
                            "code": 1,
                            "question": title,
                            "answer": decision.answer.strip(),
                            "record_id": rec["id"],
                            "human_confirmed": True,
                        }
                    )
                reason = (
                    "人工介入超时未确认，已安全跳过"
                    if decision.action == "timeout"
                    else "人工选择跳过本题"
                )
                record_store.update_record(
                    rec["id"],
                    status="skipped_uncertain",
                    uncertainty_reason=f"{result.uncertainty_reason}（{reason}）".strip("（）"),
                )
                return jsonify(
                    {
                        "code": 0,
                        "question": title,
                        "answer": "",
                        "record_id": rec["id"],
                        "reason": reason,
                    }
                )

            rec = persist_current_result("skipped_uncertain")
            return jsonify(
                {
                    "code": 0,
                    "question": title,
                    "answer": "",
                    "record_id": rec["id"],
                    "reason": result.uncertainty_reason,
                    "error_type": result.error_type,
                }
            )

        rec = persist_current_result("answered")
        return jsonify(
            {
                "code": 1,
                "question": title,
                "answer": result.answer,
                "confidence": result.confidence,
                "explanation": result.explanation,
                "record_id": rec["id"],
            }
        )

    @app.route("/api/media/<filename>", methods=["GET"])
    def media_endpoint(filename: str) -> Response:
        try:
            path = record_store.get_media_path(filename)
        except ValueError:
            return jsonify({"ok": False, "error": "非法媒体文件名"}), 400
        if not path.is_file():
            return jsonify({"ok": False, "error": "图片不存在"}), 404
        mimetype = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".webp": "image/webp",
        }[path.suffix]
        return send_from_directory(
            record_store.media_dir,
            path.name,
            mimetype=mimetype,
            max_age=31536000,
        )

    @app.route("/api/records", methods=["GET", "DELETE"])
    def records_endpoint() -> Response:
        if request.method == "DELETE":
            session_id = request.args.get("session_id") or None
            deleted = record_store.clear_records(session_id=session_id)
            return jsonify({"ok": True, "deleted": deleted})

        session_id = request.args.get("session_id") or None
        status = request.args.get("status") or None
        records = record_store.list_records(session_id=session_id, status=status)
        all_in_session = record_store.list_records(session_id=session_id)
        stats = {
            "total": len(all_in_session),
            "answered": sum(1 for r in all_in_session if r["status"] == "answered"),
            "waiting_human": sum(1 for r in all_in_session if r["status"] == "waiting_human"),
            "human_confirmed": sum(1 for r in all_in_session if r["status"] == "human_confirmed"),
            "skipped_uncertain": sum(1 for r in all_in_session if r["status"] == "skipped_uncertain"),
            "reviewed": sum(1 for r in all_in_session if r["reviewed"]),
        }
        return jsonify({"records": records, "stats": stats})

    @app.route("/api/records/<int:record_id>/resolve", methods=["POST"])
    def resolve_record(record_id: int) -> Response:
        rec = record_store.get_record(record_id)
        if not rec:
            return jsonify({"ok": False, "error": "Record not found"}), 404
        payload = request.get_json(silent=True) or {}
        action = str(payload.get("action") or "confirm").strip()
        answer = str(payload.get("answer") or "").strip()

        if action == "confirm" and not answer:
            return jsonify({"ok": False, "error": "请提供有效答案"}), 400

        woke_up = intervention.resolve(record_id, action=action, answer=answer)
        if action == "confirm":
            updated = record_store.update_record(
                record_id,
                human_answer=answer,
                status="human_confirmed",
                reviewed=True,
            )
        else:
            updated = record_store.update_record(
                record_id,
                status="skipped_uncertain",
                reviewed=True,
            )
        return jsonify({"ok": True, "woke_up_ocs": woke_up, "record": updated})

    @app.route("/api/records/<int:record_id>/review", methods=["POST"])
    def toggle_review(record_id: int) -> Response:
        rec = record_store.get_record(record_id)
        if not rec:
            return jsonify({"ok": False, "error": "Record not found"}), 404
        payload = request.get_json(silent=True) or {}
        reviewed = bool(payload.get("reviewed", not rec["reviewed"]))
        updated = record_store.update_record(record_id, reviewed=reviewed)
        return jsonify({"ok": True, "record": updated})

    @app.route("/api/records/<int:record_id>/reask", methods=["POST"])
    def reask_record(record_id: int) -> Response:
        rec = record_store.get_record(record_id)
        if not rec:
            return jsonify({"ok": False, "error": "Record not found"}), 404
        payload = request.get_json(silent=True) or {}
        settings = settings_store.get()
        provider_id = str(
            payload.get("api_provider") or rec.get("provider") or settings.api_provider
        )
        provider = get_provider(provider_id)
        connection = settings.connection_for(provider.id)
        model_override = str(payload.get("model") or connection.model).strip()
        thinking_override = str(payload.get("thinking_mode") or settings.thinking_mode)
        if thinking_override not in ("enabled", "disabled"):
            thinking_override = settings.thinking_mode
        effort_override = str(payload.get("reasoning_effort") or settings.reasoning_effort)
        if effort_override not in ("low", "high", "max"):
            effort_override = settings.reasoning_effort
        effective_settings = settings.model_copy(
            update={"min_delay_seconds": 0.0, "max_delay_seconds": 0.0}
        )
        try:
            image_data_urls = record_store.load_image_data_urls(rec.get("images", []))
        except (OSError, ValueError) as exc:
            return jsonify({"ok": False, "error": f"读取题目图片失败：{exc}"}), 400
        res = solver.solve(
            title=rec.get("prompt_title") or rec["title"],
            q_type=rec["q_type"],
            options=rec.get("prompt_options") or rec["options"],
            settings=effective_settings,
            images=image_data_urls,
            enforce_delay=False,
            provider_override=provider.id,
            model_override=model_override,
            thinking_override=thinking_override,
            reasoning_effort_override=effort_override,
        )
        new_status = "skipped_uncertain" if res.uncertain else "answered"
        updated = record_store.update_record(
            record_id,
            ai_answer=res.answer,
            ai_selected_indices=res.selected_indices,
            confidence=res.confidence,
            uncertain=res.uncertain,
            uncertainty_reason=res.uncertainty_reason,
            reasoning=res.explanation,
            status=new_status,
            model=res.model,
            provider=provider.id,
            course_hint=settings.course_hint,
            elapsed_ms=res.elapsed_ms,
            human_answer="",
            reviewed=False,
        )
        woke_up = False
        if record_id in intervention.list_pending_ids():
            woke_up = intervention.resolve(
                record_id,
                action="skip" if res.uncertain else "confirm",
                answer="" if res.uncertain else res.answer,
            )
        if res.error_type:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": res.uncertainty_reason,
                        "error_type": res.error_type,
                        "record": updated,
                        "woke_up_ocs": woke_up,
                    }
                ),
                400,
            )
        return jsonify({"ok": True, "record": updated, "woke_up_ocs": woke_up})

    @app.route("/api/export/markdown", methods=["GET"])
    def export_markdown() -> Response:
        session_id = request.args.get("session_id") or None
        md = record_store.export_markdown(session_id=session_id)
        return Response(
            md,
            mimetype="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="zhihuishu-review.md"'
            },
        )

    return app


def main() -> None:
    store = SettingsStore()
    settings = store.get()
    app = create_app(settings_store=store)
    print(f"[Zhihuishu OCS AI] Web 核对控制台已启动: http://{settings.host}:{settings.port}")
    app.run(host=settings.host, port=settings.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
