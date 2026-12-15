"""AI 服务商目录、模型能力和 OpenAI 兼容请求构造。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    description: str
    thinking: str = "toggle"  # toggle / always / none
    json_mode: bool = False
    stream_required: bool = False
    reasoning_efforts: tuple[str, ...] = ()
    vision: bool = True
    max_images: int = 4
    vision_json_mode: bool = True

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "thinking": self.thinking,
            "json_mode": self.json_mode,
            "stream_required": self.stream_required,
            "reasoning_efforts": list(self.reasoning_efforts),
            "vision": self.vision,
            "max_images": self.max_images,
            "vision_json_mode": self.vision_json_mode,
        }


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    default_base_url: str
    default_model: str
    flagship_model: str
    api_key_env: str
    models: tuple[ModelSpec, ...]
    thinking_style: str  # deepseek / enable_thinking / glm / none
    default_thinking: str = "toggle"
    custom_stream_required: bool = False

    def model_for(self, model_id: str) -> ModelSpec:
        normalized = model_id.strip()
        for model in self.models:
            if model.id.lower() == normalized.lower():
                return model
        return ModelSpec(
            id=normalized,
            label=normalized,
            description="自定义模型，能力参数由服务商兼容配置决定",
            thinking=self.default_thinking,
            json_mode=False,
            stream_required=self.custom_stream_required,
            vision=False,
            max_images=0,
            vision_json_mode=False,
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "default_base_url": self.default_base_url,
            "default_model": self.default_model,
            "flagship_model": self.flagship_model,
            "api_key_env": self.api_key_env,
            "models": [model.to_public_dict() for model in self.models],
        }


_PROVIDERS: dict[str, ProviderSpec] = {
    "deepseek": ProviderSpec(
        id="deepseek",
        label="DeepSeek",
        default_base_url="https://api.deepseek.com",
        default_model="deepseek-flash",
        flagship_model="deepseek-v4-pro",
        api_key_env="DEEPSEEK_API_KEY",
        thinking_style="deepseek",
        models=(
            ModelSpec(
                "deepseek-flash",
                "DeepSeek V4.1 Flash（1214）",
                "2026-12-14 更新的快速模型，适合日常答题",
                thinking="toggle",
                json_mode=True,
                reasoning_efforts=("low", "high", "max"),
            ),
            ModelSpec(
                "deepseek-v4-pro",
                "DeepSeek V4 Pro（0813）",
                "旗舰模型，适合复杂题目和重新核算",
                thinking="toggle",
                json_mode=True,
                reasoning_efforts=("low", "high", "max"),
            ),
        ),
    ),
    "qwen": ProviderSpec(
        id="qwen",
        label="阿里百炼 / 通义千问",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen3.7-plus",
        flagship_model="qwen4-max",
        api_key_env="DASHSCOPE_API_KEY",
        thinking_style="enable_thinking",
        models=(
            ModelSpec(
                "qwen4-max",
                "Qwen4 Max",
                "旗舰模型，效果优先",
                thinking="toggle",
                json_mode=True,
            ),
            ModelSpec(
                "qwen3.7-plus",
                "Qwen3.7 Plus",
                "能力、速度与成本均衡",
                thinking="toggle",
                json_mode=True,
            ),
            ModelSpec(
                "qwen3.8-flash",
                "Qwen3.8 Flash",
                "快速且低成本",
                thinking="toggle",
                json_mode=True,
            ),
        ),
    ),
    "glm": ProviderSpec(
        id="glm",
        label="智谱 GLM",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        default_model="glm-5.3-flash",
        flagship_model="glm-5.4",
        api_key_env="GLM_API_KEY",
        thinking_style="glm",
        models=(
            ModelSpec(
                "glm-5.4",
                "GLM-5.4",
                "最新旗舰，仅支持开启思考",
                thinking="always",
                json_mode=True,
            ),
            ModelSpec(
                "glm-5.3",
                "GLM-5.3",
                "高性能推理与长程任务",
                thinking="always",
                json_mode=True,
                vision=False,
                max_images=0,
                vision_json_mode=False,
            ),
            ModelSpec(
                "glm-5.3-flash",
                "GLM-5.3-Flash",
                "通用快速模型",
                thinking="always",
                json_mode=True,
            ),
            ModelSpec(
                "glm-5.3-flashx",
                "GLM-5.3-FlashX",
                "更高响应速度",
                thinking="always",
                json_mode=True,
            ),
            ModelSpec(
                "glm-4.7-flash",
                "GLM-4.7-Flash",
                "免费文本模型",
                thinking="toggle",
                json_mode=True,
                vision=False,
                max_images=0,
                vision_json_mode=False,
            ),
        ),
    ),
    "mimo": ProviderSpec(
        id="mimo",
        label="小米 MiMo",
        default_base_url="https://api.xiaomimimo.com/v1",
        default_model="mimo-v2.6-flash",
        flagship_model="mimo-v2.6-pro",
        api_key_env="MIMO_API_KEY",
        thinking_style="none",
        default_thinking="always",
        custom_stream_required=True,
        models=(
            ModelSpec(
                "mimo-v2.6-pro",
                "MiMo-V2.6-Pro",
                "旗舰全模态模型，使用流式响应",
                thinking="always",
                json_mode=False,
                stream_required=True,
            ),
            ModelSpec(
                "mimo-v2.6-flash",
                "MiMo-V2.6-Flash",
                "快速模型，使用流式响应",
                thinking="always",
                json_mode=False,
                stream_required=True,
            ),
            ModelSpec(
                "mimo-v2.6-pro-ultraspeed",
                "MiMo-V2.6-Pro-UltraSpeed",
                "旗舰极速版本，使用流式响应",
                thinking="always",
                json_mode=False,
                stream_required=True,
            ),
        ),
    ),
}

_PROVIDER_ALIASES = {
    "aliyun": "qwen",
    "bailian": "qwen",
    "dashscope": "qwen",
    "zhipu": "glm",
    "zai": "glm",
    "xiaomi": "mimo",
}


def normalize_provider_id(provider_id: str) -> str:
    normalized = provider_id.strip().lower()
    return _PROVIDER_ALIASES.get(normalized, normalized)


def get_provider(provider_id: str) -> ProviderSpec:
    normalized = normalize_provider_id(provider_id)
    if normalized not in _PROVIDERS:
        raise ValueError(f"不支持的 AI 服务商：{provider_id}")
    return _PROVIDERS[normalized]


def get_provider_catalog() -> list[dict[str, Any]]:
    return [provider.to_public_dict() for provider in _PROVIDERS.values()]


def _api_root(provider: ProviderSpec, base_url: str) -> str:
    root = base_url.strip().rstrip("/")
    suffix = "/chat/completions"
    if root.endswith(suffix):
        root = root[: -len(suffix)]
    if provider.id == "deepseek" and not root.endswith("/v1"):
        root += "/v1"
    return root


def build_chat_request(
    provider_id: str,
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    thinking_mode: str,
    reasoning_effort: str = "high",
    has_images: bool = False,
) -> tuple[str, dict[str, Any], ModelSpec]:
    provider = get_provider(provider_id)
    model = provider.model_for(model_id)
    payload: dict[str, Any] = {"model": model.id, "messages": messages}

    if model.json_mode and (not has_images or model.vision_json_mode):
        payload["response_format"] = {"type": "json_object"}

    thinking_enabled = model.thinking == "always" or (
        model.thinking == "toggle" and thinking_mode == "enabled"
    )
    if model.thinking != "none":
        if provider.thinking_style == "enable_thinking":
            payload["enable_thinking"] = thinking_enabled
        elif provider.thinking_style in {"deepseek", "glm"}:
            payload["thinking"] = {"type": "enabled" if thinking_enabled else "disabled"}

    if thinking_enabled and reasoning_effort in model.reasoning_efforts:
        payload["reasoning_effort"] = reasoning_effort

    if provider.id == "deepseek" and not thinking_enabled:
        payload["temperature"] = 0.1
    if model.stream_required:
        payload["stream"] = True

    return f"{_api_root(provider, base_url)}/chat/completions", payload, model


def build_models_request(provider_id: str, base_url: str) -> str:
    provider = get_provider(provider_id)
    return f"{_api_root(provider, base_url)}/models"


def models_with_updates(provider_id: str, model_ids: list[str]) -> list[dict[str, Any]]:
    provider = get_provider(provider_id)
    ordered: list[ModelSpec] = list(provider.models)
    known = {model.id.lower() for model in ordered}
    for model_id in model_ids:
        normalized = model_id.strip()
        if normalized and normalized.lower() not in known:
            ordered.append(provider.model_for(normalized))
            known.add(normalized.lower())
    return [model.to_public_dict() for model in ordered]