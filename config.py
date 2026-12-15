from __future__ import annotations

import json
import os
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from providers import ProviderSpec, get_provider, normalize_provider_id

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_SETTINGS_PATH = DATA_DIR / "settings.json"
load_dotenv(ROOT_DIR / ".env", override=False)


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "********"
    return f"{value[:4]}****{value[-4:]}"


class ProviderConnection(BaseModel):
    api_key: str = ""
    base_url: str = ""
    model: str = ""


def _provider_defaults() -> dict[str, ProviderConnection]:
    values = {
        "deepseek": ProviderConnection(
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        ),
        "qwen": ProviderConnection(
            api_key=os.getenv("DASHSCOPE_API_KEY", ""),
            base_url=os.getenv(
                "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
            ),
            model=os.getenv("DASHSCOPE_MODEL", "qwen3.7-plus"),
        ),
        "glm": ProviderConnection(
            api_key=os.getenv("GLM_API_KEY") or os.getenv("ZAI_API_KEY", ""),
            base_url=os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            model=os.getenv("GLM_MODEL", "glm-5.3-flash"),
        ),
        "mimo": ProviderConnection(
            api_key=os.getenv("MIMO_API_KEY", ""),
            base_url=os.getenv("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1"),
            model=os.getenv("MIMO_MODEL", "mimo-v2.6-flash"),
        ),
    }
    return values


class AppSettings(BaseModel):
    api_provider: str = Field(default_factory=lambda: os.getenv("AI_PROVIDER", "deepseek"))
    providers: dict[str, ProviderConnection] = Field(default_factory=_provider_defaults)
    thinking_mode: str = Field(
        default_factory=lambda: (
            "enabled" if os.getenv("DEEPSEEK_THINKING_MODE", "disabled") == "enabled" else "disabled"
        )
    )
    reasoning_effort: str = Field(default_factory=lambda: os.getenv("REASONING_EFFORT", "high"))
    host: str = Field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.getenv("PORT", "8765")), ge=1, le=65535)
    min_delay_seconds: int = Field(
        default_factory=lambda: int(os.getenv("MIN_DELAY_SECONDS", "3")), ge=0, le=60
    )
    max_delay_seconds: int = Field(
        default_factory=lambda: int(os.getenv("MAX_DELAY_SECONDS", "6")), ge=0, le=120
    )
    confidence_threshold: float = Field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.78")), ge=0, le=1
    )
    uncertain_mode: str = Field(default_factory=lambda: os.getenv("UNCERTAIN_MODE", "wait_human"))
    human_wait_timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("HUMAN_WAIT_TIMEOUT_SECONDS", "120")), ge=10, le=600
    )
    use_cache: bool = True
    course_hint: str = ""
    active_session: str = "default"

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_fields(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = deepcopy(value)
        providers = data.get("providers") or {}
        if not isinstance(providers, dict):
            return data
        providers = deepcopy(providers)
        deepseek = deepcopy(providers.get("deepseek") or {})
        for old_key, new_key in (
            ("deepseek_api_key", "api_key"),
            ("deepseek_base_url", "base_url"),
            ("deepseek_model", "model"),
        ):
            if old_key in data:
                deepseek[new_key] = data.pop(old_key)
        if deepseek:
            providers["deepseek"] = deepseek
        data["providers"] = providers
        return data

    @field_validator("api_provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        return get_provider(value).id

    @field_validator("thinking_mode")
    @classmethod
    def validate_thinking_mode(cls, value: str) -> str:
        if value not in {"enabled", "disabled"}:
            raise ValueError("思考模式仅支持 enabled 或 disabled")
        return value

    @field_validator("reasoning_effort")
    @classmethod
    def validate_reasoning_effort(cls, value: str) -> str:
        if value not in {"low", "high", "max"}:
            raise ValueError("推理力度仅支持 low、high 或 max")
        return value

    @field_validator("uncertain_mode")
    @classmethod
    def validate_uncertain_mode(cls, value: str) -> str:
        if value not in {"wait_human", "skip_and_flag"}:
            raise ValueError("不确定处理模式无效")
        return value

    @model_validator(mode="after")
    def complete_provider_settings(self) -> "AppSettings":
        defaults = _provider_defaults()
        completed: dict[str, ProviderConnection] = {}
        for provider_id, connection in defaults.items():
            current = self.providers.get(provider_id)
            if current is None:
                completed[provider_id] = connection
                continue
            spec = get_provider(provider_id)
            model = current.model.strip() or spec.default_model
            if provider_id == "deepseek":
                if model == "deepseek-chat":
                    model = "deepseek-flash"
                elif model == "deepseek-reasoner":
                    model = "deepseek-v4-pro"
            completed[provider_id] = ProviderConnection(
                api_key=current.api_key,
                base_url=current.base_url.strip() or spec.default_base_url,
                model=model,
            )
        self.providers = completed
        if self.max_delay_seconds < self.min_delay_seconds:
            self.min_delay_seconds, self.max_delay_seconds = (
                self.max_delay_seconds,
                self.min_delay_seconds,
            )
        return self

    @property
    def active_connection(self) -> ProviderConnection:
        return self.providers[self.api_provider]

    def connection_for(self, provider_id: str) -> ProviderConnection:
        return self.providers[get_provider(provider_id).id]

    @property
    def provider_spec(self) -> ProviderSpec:
        return get_provider(self.api_provider)

    @property
    def api_key(self) -> str:
        return self.active_connection.api_key

    @property
    def base_url(self) -> str:
        return self.active_connection.base_url

    @property
    def model(self) -> str:
        return self.active_connection.model

    # 兼容原有调用方和旧版测试。
    @property
    def deepseek_api_key(self) -> str:
        return self.providers["deepseek"].api_key

    @property
    def deepseek_base_url(self) -> str:
        return self.providers["deepseek"].base_url

    @property
    def deepseek_model(self) -> str:
        return self.providers["deepseek"].model

    def model_copy(
        self, *, update: dict[str, Any] | None = None, deep: bool = False
    ) -> "AppSettings":
        updates = deepcopy(update or {})
        if not any(
            key in updates
            for key in ("deepseek_api_key", "deepseek_base_url", "deepseek_model")
        ):
            return super().model_copy(update=updates, deep=deep)
        data = self.model_dump()
        for key, value in updates.items():
            if key == "deepseek_api_key":
                data["providers"]["deepseek"]["api_key"] = value
            elif key == "deepseek_base_url":
                data["providers"]["deepseek"]["base_url"] = value
            elif key == "deepseek_model":
                data["providers"]["deepseek"]["model"] = value
            elif key in data:
                data[key] = value
        return AppSettings.model_validate(data)

    def to_public_dict(self) -> dict[str, Any]:
        data = self.model_dump()
        for connection in data["providers"].values():
            connection["api_key"] = mask_secret(connection["api_key"])
        data.update(
            {
                "provider_label": self.provider_spec.label,
                "flagship_model": self.provider_spec.flagship_model,
                "api_key": mask_secret(self.api_key),
                "base_url": self.base_url,
                "model": self.model,
                "deepseek_api_key": mask_secret(self.deepseek_api_key),
                "deepseek_base_url": self.deepseek_base_url,
                "deepseek_model": self.deepseek_model,
            }
        )
        return data


class SettingsStore:
    def __init__(self, path: Path | str = DEFAULT_SETTINGS_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._settings = self._load()

    def _load(self) -> AppSettings:
        defaults = AppSettings()
        if not self.path.exists():
            return defaults
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("配置根节点必须是对象")
            if (
                not raw.get("deepseek_api_key")
                and defaults.deepseek_api_key
                and "deepseek_api_key" in raw
            ):
                raw.pop("deepseek_api_key")
            settings = AppSettings.model_validate(raw)
            old_model = (raw.get("providers", {}).get("deepseek", {}) or {}).get(
                "model", raw.get("deepseek_model", "")
            )
            if (
                old_model == "deepseek-reasoner"
                and "thinking_mode" not in raw
            ):
                settings.thinking_mode = "enabled"
            return settings
        except (OSError, ValueError, json.JSONDecodeError):
            return defaults

    def get(self) -> AppSettings:
        with self._lock:
            return self._settings.model_copy(deep=True)

    def public(self) -> dict[str, Any]:
        return self.get().to_public_dict()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._settings.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def update(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            data = deepcopy(self._settings.model_dump())
            target_provider = normalize_provider_id(
                str(updates.get("api_provider", self._settings.api_provider))
            )
            get_provider(target_provider)
            data["api_provider"] = target_provider

            for key in ("api_key", "base_url", "model"):
                if key not in updates:
                    continue
                if key == "api_key" and updates[key] == "__KEEP__":
                    continue
                data["providers"][target_provider][key] = str(updates[key]).strip()

            for old_key, new_key in (
                ("deepseek_api_key", "api_key"),
                ("deepseek_base_url", "base_url"),
                ("deepseek_model", "model"),
            ):
                if old_key not in updates or updates[old_key] == "__KEEP__":
                    continue
                data["providers"]["deepseek"][new_key] = str(updates[old_key]).strip()

            for key in (
                "thinking_mode",
                "reasoning_effort",
                "host",
                "port",
                "min_delay_seconds",
                "max_delay_seconds",
                "confidence_threshold",
                "uncertain_mode",
                "human_wait_timeout_seconds",
                "use_cache",
                "course_hint",
                "active_session",
            ):
                if key in updates:
                    data[key] = updates[key]

            self._settings = AppSettings.model_validate(data)
            self._save()
            return self._settings.to_public_dict()
