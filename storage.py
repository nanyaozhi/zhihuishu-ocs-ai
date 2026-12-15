"""SQLite storage for question records, AI explanations, and review logs."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DATA_DIR
from media import ImageAttachment

DEFAULT_DB_PATH = DATA_DIR / "records.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def compute_question_hash(q_type: str, title: str, options: list[str]) -> str:
    """Compute a stable hash independent of random option order."""
    normalized_title = " ".join(title.split()).strip().lower()
    normalized_options = sorted(" ".join(opt.split()).strip().lower() for opt in options)
    payload = json.dumps(
        {"type": q_type, "title": normalized_title, "options": normalized_options},
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RecordStore:
    """Thread-safe SQLite store for answered and pending questions."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self.media_dir = self._db_path.parent / "media"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS question_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    question_hash TEXT NOT NULL,
                    title TEXT NOT NULL,
                    q_type TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    prompt_title TEXT NOT NULL DEFAULT '',
                    prompt_options_json TEXT NOT NULL DEFAULT '[]',
                    images_json TEXT NOT NULL DEFAULT '[]',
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
                    provider TEXT NOT NULL DEFAULT 'deepseek',
                    course_hint TEXT NOT NULL DEFAULT '',
                    elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    from_cache INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(question_records)").fetchall()
            }
            if "provider" not in columns:
                conn.execute(
                    "ALTER TABLE question_records "
                    "ADD COLUMN provider TEXT NOT NULL DEFAULT 'deepseek'"
                )
            if "course_hint" not in columns:
                conn.execute(
                    "ALTER TABLE question_records "
                    "ADD COLUMN course_hint TEXT NOT NULL DEFAULT ''"
                )
            for column, definition in (
                ("prompt_title", "TEXT NOT NULL DEFAULT ''"),
                ("prompt_options_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("images_json", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if column not in columns:
                    conn.execute(
                        f"ALTER TABLE question_records ADD COLUMN {column} {definition}"
                    )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_records_hash ON question_records(question_hash)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_records_cache "
                "ON question_records(question_hash, provider, model)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_records_session ON question_records(session_id)"
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["options"] = json.loads(d.pop("options_json") or "[]")
        d["prompt_options"] = json.loads(d.pop("prompt_options_json") or "[]")
        d["images"] = json.loads(d.pop("images_json") or "[]")
        d["image_count"] = len(d["images"])
        d["ai_selected_indices"] = json.loads(
            d.pop("ai_selected_indices_json") or "[]"
        )
        d["uncertain"] = bool(d["uncertain"])
        d["reviewed"] = bool(d["reviewed"])
        d["from_cache"] = bool(d["from_cache"])
        d["effective_answer"] = d["human_answer"] or d["ai_answer"]
        return d

    def create_record(
        self,
        *,
        session_id: str,
        question_hash: str,
        title: str,
        q_type: str,
        options: list[str],
        ai_answer: str,
        ai_selected_indices: list[int],
        confidence: float,
        uncertain: bool,
        uncertainty_reason: str,
        reasoning: str,
        status: str,
        model: str,
        elapsed_ms: int,
        from_cache: bool = False,
        human_answer: str = "",
        provider: str = "deepseek",
        course_hint: str = "",
        prompt_title: str = "",
        prompt_options: list[str] | None = None,
        images: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        stored_prompt_title = prompt_title or title
        stored_prompt_options = options if prompt_options is None else prompt_options
        image_metadata = images or []
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO question_records (
                    session_id, question_hash, title, q_type, options_json,
                    prompt_title, prompt_options_json, images_json,
                    ai_answer, ai_selected_indices_json, confidence, uncertain,
                    uncertainty_reason, reasoning, status, human_answer,
                    reviewed, model, provider, course_hint, elapsed_ms,
                    from_cache, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    question_hash,
                    title,
                    q_type,
                    json.dumps(options, ensure_ascii=False),
                    stored_prompt_title,
                    json.dumps(stored_prompt_options, ensure_ascii=False),
                    json.dumps(image_metadata, ensure_ascii=False),
                    ai_answer,
                    json.dumps(ai_selected_indices),
                    float(confidence),
                    1 if uncertain else 0,
                    uncertainty_reason,
                    reasoning,
                    status,
                    human_answer,
                    model,
                    provider,
                    course_hint,
                    int(elapsed_ms),
                    1 if from_cache else 0,
                    now,
                    now,
                ),
            )
            record_id = cur.lastrowid
            conn.commit()
            row = conn.execute(
                "SELECT * FROM question_records WHERE id = ?", (record_id,)
            ).fetchone()
            assert row is not None
            return self._row_to_dict(row)

    def update_record(self, record_id: int, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_record(record_id)
        allowed = {
            "ai_answer",
            "ai_selected_indices_json",
            "confidence",
            "uncertain",
            "uncertainty_reason",
            "reasoning",
            "status",
            "human_answer",
            "reviewed",
            "model",
            "provider",
            "course_hint",
            "elapsed_ms",
        }
        updates: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "ai_selected_indices":
                updates["ai_selected_indices_json"] = json.dumps(v)
            elif k in allowed:
                if k in ("uncertain", "reviewed"):
                    updates[k] = 1 if v else 0
                else:
                    updates[k] = v
        if not updates:
            return self.get_record(record_id)
        updates["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{col} = ?" for col in updates)
        params = list(updates.values()) + [record_id]
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE question_records SET {cols} WHERE id = ?", params)
            conn.commit()
            row = conn.execute(
                "SELECT * FROM question_records WHERE id = ?", (record_id,)
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def get_record(self, record_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM question_records WHERE id = ?", (record_id,)
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def save_images(self, attachments: list[ImageAttachment]) -> list[dict[str, Any]]:
        """按内容摘要原子保存图片，返回可序列化元数据。"""
        metadata: list[dict[str, Any]] = []
        with self._lock:
            for attachment in attachments:
                path = self.media_dir / attachment.filename
                if not path.exists():
                    temporary = path.with_suffix(path.suffix + ".tmp")
                    temporary.write_bytes(attachment.data)
                    temporary.replace(path)
                metadata.append(attachment.to_metadata())
        return metadata

    def get_media_path(self, filename: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{64}\.(?:png|jpg|webp)", filename):
            raise ValueError("非法媒体文件名")
        path = (self.media_dir / filename).resolve()
        if path.parent != self.media_dir.resolve():
            raise ValueError("非法媒体路径")
        return path

    def load_image_data_urls(self, metadata: list[dict[str, Any]]) -> list[str]:
        data_urls: list[str] = []
        for item in metadata:
            path = self.get_media_path(str(item.get("file") or ""))
            if not path.is_file():
                raise FileNotFoundError(f"图片文件不存在：{path.name}")
            mime = str(item.get("mime") or "image/png")
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            data_urls.append(f"data:{mime};base64,{encoded}")
        return data_urls

    def find_cached_answer(
        self,
        question_hash: str,
        provider: str | None = None,
        model: str | None = None,
        course_hint: str | None = None,
    ) -> dict[str, Any] | None:
        clauses = ["question_hash = ?"]
        params: list[Any] = [question_hash]
        for column, value in (
            ("provider", provider),
            ("model", model),
            ("course_hint", course_hint),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        clauses.extend(
            [
                "status IN ('answered', 'human_confirmed')",
                "(human_answer != '' OR ai_answer != '')",
            ]
        )
        where = " AND ".join(clauses)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM question_records WHERE {where} ORDER BY id DESC LIMIT 1",
                params,
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def list_records(
        self, session_id: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM question_records {where} ORDER BY id DESC",
                params,
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def clear_records(self, session_id: str | None = None) -> int:
        with self._lock, self._connect() as conn:
            if session_id:
                cur = conn.execute(
                    "DELETE FROM question_records WHERE session_id = ?", (session_id,)
                )
            else:
                cur = conn.execute("DELETE FROM question_records")
            conn.commit()
            return cur.rowcount

    def export_markdown(self, session_id: str | None = None) -> str:
        records = list(reversed(self.list_records(session_id=session_id)))
        lines = [
            "# 智慧树答题核对记录",
            "",
            f"- 导出时间：{utc_now_iso()}",
            f"- 场次：{session_id or '全部'}",
            f"- 题目总数：{len(records)}",
            "",
        ]
        type_labels = {
            "single": "单选题",
            "multiple": "多选题",
            "judgement": "判断题",
            "completion": "填空题",
            "unknown": "未知题型",
        }
        status_labels = {
            "answered": "AI已作答",
            "human_confirmed": "人工已确认",
            "waiting_human": "等待人工介入",
            "skipped_uncertain": "不确定已跳过",
            "error": "异常",
        }
        for idx, rec in enumerate(records, start=1):
            t_label = type_labels.get(rec["q_type"], rec["q_type"])
            s_label = status_labels.get(rec["status"], rec["status"])
            lines.append(f"## {idx}. 【{t_label}】{rec['title']}")
            lines.append(
                f"- **状态**：{s_label} | **置信度**：{rec['confidence']:.0%} | "
                f"**人工核对**：{'已核对' if rec['reviewed'] else '未核对'}"
            )
            lines.append(
                f"- **服务商**：{rec.get('provider', 'deepseek')} | "
                f"**模型**：{rec['model'] or '未知'}"
            )
            if rec["options"]:
                lines.append("- **选项**：")
                for opt_idx, opt in enumerate(rec["options"]):
                    letter = chr(65 + opt_idx) if opt_idx < 26 else str(opt_idx + 1)
                    lines.append(f"  - {letter}. {opt}")
            lines.append(f"- **最终答案**：`{rec['effective_answer'] or '（未作答）'}`")
            if rec["uncertainty_reason"]:
                lines.append(f"- **不确定原因**：{rec['uncertainty_reason']}")
            lines.append(f"- **AI 解析**：{rec['reasoning'] or '无'}")
            lines.append("")
        return "\n".join(lines)
