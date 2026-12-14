"""Flask server for OCS AnswererWrapper API and local Web Review Dashboard."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_from_directory

from config import AppSettings, SettingsStore, mask_secret
from intervention import InterventionManager
from solver import DeepSeekSolver, normalize_question_type, parse_options
from storage import RecordStore, compute_question_hash

WEB_DIR = Path(__file__).resolve().parent / "web"


def build_ocs_wrapper_config(host: str = "127.0.0.1", port: int = 8765) -> list[dict[str, Any]]:
    """Return the AnswererWrapper JSON config for OCS v5.x."""
    return [
        {
            "name": "DeepSeek AI 本地核对题库",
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
    solver: DeepSeekSolver | None = None,
    intervention: InterventionManager | None = None,
) -> Flask:
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
    settings_store = settings_store or SettingsStore()
    record_store = record_store or RecordStore()
    solver = solver or DeepSeekSolver()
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
                "model": settings.deepseek_model,
                "thinking_mode": settings.thinking_mode,
                "has_api_key": bool(settings.deepseek_api_key),
                "pending_interventions": intervention.list_pending_ids(),
            }
        )

    @app.route("/api/ocs-config", methods=["GET"])
    def ocs_config() -> Response:
        settings = settings_store.get()
        host = "127.0.0.1" if settings.host == "0.0.0.0" else settings.host
        return jsonify(build_ocs_wrapper_config(host=host, port=settings.port))

    @app.route("/api/settings", methods=["GET", "POST"])
    def settings_endpoint() -> Response:
        if request.method == "GET":
            s = settings_store.get()
            data = s.model_dump()
            data["has_api_key"] = bool(s.deepseek_api_key)
            data["deepseek_api_key_masked"] = mask_secret(s.deepseek_api_key)
            data["deepseek_api_key"] = "__KEEP__" if s.deepseek_api_key else ""
            return jsonify(data)

        payload = request.get_json(silent=True) or {}
        try:
            updated = settings_store.update(payload)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        out = updated.model_dump()
        out["has_api_key"] = bool(updated.deepseek_api_key)
        out["deepseek_api_key_masked"] = mask_secret(updated.deepseek_api_key)
        out["deepseek_api_key"] = "__KEEP__" if updated.deepseek_api_key else ""
        return jsonify({"ok": True, "settings": out})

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
        settings = settings_store.get()
        session_id = str(payload.get("session_id") or settings.active_session or "default")
        q_hash = compute_question_hash(q_type, title, options)

        # Check cache for exact question (regardless of randomized option order)
        if settings.use_cache:
            cached = record_store.find_cached_answer(q_hash)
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
                ]
                if not existing_in_session:
                    record_store.create_record(
                        session_id=session_id,
                        question_hash=q_hash,
                        title=title,
                        q_type=q_type,
                        options=options,
                        ai_answer=cached["ai_answer"],
                        ai_selected_indices=cached["ai_selected_indices"],
                        confidence=cached["confidence"],
                        uncertain=cached["uncertain"],
                        uncertainty_reason=cached["uncertainty_reason"],
                        reasoning=cached["reasoning"],
                        status=cached["status"],
                        model=cached["model"],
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
            title=title,
            q_type=q_type,
            options=options,
            settings=settings,
            enforce_delay=True,
        )

        if result.uncertain:
            if settings.uncertain_mode == "wait_human":
                rec = record_store.create_record(
                    session_id=session_id,
                    question_hash=q_hash,
                    title=title,
                    q_type=q_type,
                    options=options,
                    ai_answer=result.answer,
                    ai_selected_indices=result.selected_indices,
                    confidence=result.confidence,
                    uncertain=True,
                    uncertainty_reason=result.uncertainty_reason,
                    reasoning=result.explanation,
                    status="waiting_human",
                    model=result.model,
                    elapsed_ms=result.elapsed_ms,
                )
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

            # skip_and_flag mode
            rec = record_store.create_record(
                session_id=session_id,
                question_hash=q_hash,
                title=title,
                q_type=q_type,
                options=options,
                ai_answer=result.answer,
                ai_selected_indices=result.selected_indices,
                confidence=result.confidence,
                uncertain=True,
                uncertainty_reason=result.uncertainty_reason,
                reasoning=result.explanation,
                status="skipped_uncertain",
                model=result.model,
                elapsed_ms=result.elapsed_ms,
            )
            return jsonify(
                {
                    "code": 0,
                    "question": title,
                    "answer": "",
                    "record_id": rec["id"],
                    "reason": result.uncertainty_reason,
                }
            )

        rec = record_store.create_record(
            session_id=session_id,
            question_hash=q_hash,
            title=title,
            q_type=q_type,
            options=options,
            ai_answer=result.answer,
            ai_selected_indices=result.selected_indices,
            confidence=result.confidence,
            uncertain=False,
            uncertainty_reason="",
            reasoning=result.explanation,
            status="answered",
            model=result.model,
            elapsed_ms=result.elapsed_ms,
        )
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
        model_override = str(payload.get("model") or "").strip()
        thinking_override = str(payload.get("thinking_mode") or "").strip()
        updates: dict[str, Any] = {
            "deepseek_model": model_override or settings.deepseek_model,
            "min_delay_seconds": 0.0,
            "max_delay_seconds": 0.0,
        }
        if thinking_override in ("enabled", "disabled"):
            updates["thinking_mode"] = thinking_override
        effective_settings: AppSettings = settings.model_copy(update=updates)
        res = solver.solve(
            title=rec["title"],
            q_type=rec["q_type"],
            options=rec["options"],
            settings=effective_settings,
            enforce_delay=False,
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
            elapsed_ms=res.elapsed_ms,
        )
        return jsonify({"ok": True, "record": updated})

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
