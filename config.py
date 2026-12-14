"""Configuration management for Zhihuishu OCS AI Answerer."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_PATH = DATA_DIR / "settings.json"

load_dotenv(BASE_DIR / ".env")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class AppSettings(BaseModel):
    """Runtime settings persisted to data/settings.json with .env defaults."""

    deepseek_api_key: str = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "").strip()
    )
    deepseek_base_url: str = Field(
        default_factory=lambda: os.getenv(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        ).strip()
        or "https://api.deepseek.com"
    )
    deepseek_model: str = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip()
        or "deepseek-flash"
    )
    thinking_mode: Literal["disabled", "enabled"] = Field(
        default_factory=lambda: (
            "enabled"
            if os.getenv("DEEPSEEK_THINKING_MODE", "disabled").strip() == "enabled"
            else "disabled"
        )
    )
    min_delay_seconds: float = Field(
        default_factory=lambda: _env_float("MIN_DELAY_SECONDS", 3.0), ge=0.0, le=60.0
    )
    max_delay_seconds: float = Field(
        default_factory=lambda: _env_float("MAX_DELAY_SECONDS", 6.0), ge=0.0, le=120.0
    )
    confidence_threshold: float = Field(
        default_factory=lambda: _env_float("CONFIDENCE_THRESHOLD", 0.78),
        ge=0.0,
        le=1.0,
    )
    uncertain_mode: Literal["wait_human", "skip_and_flag"] = Field(
        default_factory=lambda: (
            "skip_and_flag"
            if os.getenv("UNCERTAIN_MODE", "wait_human").strip() == "skip_and_flag"
            else "wait_human"
        )
    )
    human_wait_timeout_seconds: int = Field(
        default_factory=lambda: _env_int("HUMAN_WAIT_TIMEOUT_SECONDS", 120),
        ge=10,
        le=600,
    )
    use_cache: bool = True
    course_hint: str = ""
    active_session: str = "default"
    host: str = Field(
        default_factory=lambda: os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
    )
    port: int = Field(default_factory=lambda: _env_int("PORT", 8765), ge=1, le=65535)


class SettingsStore:
    """Thread-safe loader and saver for AppSettings."""

    def __init__(self, path: Path = SETTINGS_PATH) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._settings = self._load_initial()

    def _load_initial(self) -> AppSettings:
        base = AppSettings()
        if not self._path.exists():
            return base
        try:
            saved = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return base
        merged = base.model_dump()
        for key, value in saved.items():
            if key in merged:
                # Keep .env API key if saved key is empty
                if key == "deepseek_api_key" and not value and merged[key]:
                    continue
                merged[key] = value
        # Migrate legacy V3/R1 model names to V4 models + thinking_mode
        if merged.get("deepseek_model") == "deepseek-chat":
            merged["deepseek_model"] = "deepseek-flash"
            merged.setdefault("thinking_mode", "disabled")
        elif merged.get("deepseek_model") == "deepseek-reasoner":
            merged["deepseek_model"] = "deepseek-v4-pro"
            if "thinking_mode" not in saved:
                merged["thinking_mode"] = "enabled"
        settings = AppSettings(**merged)
        if settings.max_delay_seconds < settings.min_delay_seconds:
            settings.max_delay_seconds = settings.min_delay_seconds
        return settings

    def get(self) -> AppSettings:
        with self._lock:
            return self._settings.model_copy()

    def update(self, patch: dict) -> AppSettings:
        with self._lock:
            current = self._settings.model_dump()
            for key, value in patch.items():
                if key not in current:
                    continue
                if key == "deepseek_api_key" and value == "__KEEP__":
                    continue
                current[key] = value
            updated = AppSettings(**current)
            if updated.max_delay_seconds < updated.min_delay_seconds:
                updated.max_delay_seconds = updated.min_delay_seconds
            self._settings = updated
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(updated.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return updated.model_copy()


def mask_secret(secret: str) -> str:
    """Return a masked representation of an API key for UI display."""
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}{'*' * (len(secret) - 8)}{secret[-4:]}"
