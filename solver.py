"""DeepSeek AI solver, prompt construction, and OCS answer normalization."""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from config import AppSettings
from providers import build_chat_request, build_models_request, get_provider

OPTION_PREFIX_RE = re.compile(r"^\s*[\(（]?([A-Ha-h])[\.、．)）:：]\s*")
STANDALONE_LABEL_RE = re.compile(
    r"^\s*(?:[\(（][A-Ha-h][\)）]|[\(（]?[A-Ha-h][\)）]?[\.、．:：])\s*$"
)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def normalize_question_type(raw_type: Any) -> str:
    """Normalize OCS / Zhihuishu question type strings."""
    if raw_type is None:
        return "unknown"
    text = str(raw_type).strip().lower()
    mapping = {
        "single": "single",
        "单选题": "single",
        "单选": "single",
        "0": "single",
        "multiple": "multiple",
        "多选题": "multiple",
        "多选": "multiple",
        "1": "multiple",
        "judgement": "judgement",
        "judgment": "judgement",
        "判断题": "judgement",
        "判断": "judgement",
        "4": "judgement",
        "completion": "completion",
        "填空题": "completion",
        "填空": "completion",
        "3": "completion",
    }
    if text in mapping:
        return mapping[text]
    if "单选" in text:
        return "single"
    if "多选" in text:
        return "multiple"
    if "判断" in text:
        return "judgement"
    if "填空" in text:
        return "completion"
    return "unknown"


def clean_option_text(text: str) -> str:
    """Strip leading 'A. ' / 'B、' labels so randomized options match by content."""
    stripped = text.strip()
    cleaned = OPTION_PREFIX_RE.sub("", stripped, count=1).strip()
    return cleaned or stripped


def parse_options(raw_options: Any) -> list[str]:
    """Parse OCS options (string, JSON array string, or list) into clean option texts."""
    if raw_options is None:
        return []
    items: list[str] = []
    if isinstance(raw_options, list):
        items = [str(x) for x in raw_options]
    elif isinstance(raw_options, str):
        text = raw_options.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    items = [str(x) for x in parsed]
            except json.JSONDecodeError:
                items = text.splitlines()
        else:
            items = text.splitlines()
    else:
        items = [str(raw_options)]

    non_empty = [str(item).strip() for item in items if str(item).strip()]
    cleaned_list: list[str] = []
    for idx, raw_item in enumerate(non_empty):
        if (
            STANDALONE_LABEL_RE.match(raw_item)
            and idx + 1 < len(non_empty)
            and not STANDALONE_LABEL_RE.match(non_empty[idx + 1])
        ):
            continue
        val = clean_option_text(raw_item)
        if val:
            cleaned_list.append(val)
    return cleaned_list


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model output, handling markdown fences."""
    raw = text.strip()
    fence_match = JSON_FENCE_RE.search(raw)
    if fence_match:
        raw = fence_match.group(1).strip()
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidate = raw[start : end + 1]
        data = json.loads(candidate)
        if isinstance(data, dict):
            return data
    raise ValueError("AI 返回内容不是有效的 JSON 对象")


def _match_fallback_indices(answer_text: str, options: list[str]) -> list[int]:
    """Try matching letter labels (A/B) or substring text when indices are missing."""
    if not answer_text or not options:
        return []
    trimmed = answer_text.strip()
    # Check pure letter pattern like "A", "AC", "A#C", "A, B"
    letter_only = re.sub(r"[\s,#，、;；]+", "", trimmed).upper()
    if letter_only and re.fullmatch(r"[A-H]+", letter_only):
        indices = []
        for ch in letter_only:
            idx = ord(ch) - ord("A")
            if 0 <= idx < len(options) and idx not in indices:
                indices.append(idx)
        if indices:
            return indices

    parts = [p.strip() for p in re.split(r"[#\n]+", trimmed) if p.strip()]
    matched: list[int] = []
    for part in parts:
        cleaned_part = clean_option_text(part).lower()
        for idx, opt in enumerate(options):
            opt_low = opt.lower()
            if cleaned_part == opt_low or cleaned_part in opt_low or opt_low in cleaned_part:
                if idx not in matched:
                    matched.append(idx)
                break
    return matched


def match_answer_indices(answer_text: str, options: list[str]) -> list[int]:
    """将缓存中的答案文本重新映射到当前选项顺序。"""
    return _match_fallback_indices(answer_text, options)


@dataclass
class SolveResult:
    answer: str
    selected_indices: list[int]
    confidence: float
    uncertain: bool
    uncertainty_reason: str
    explanation: str
    model: str
    elapsed_ms: int
    error: str = ""
    error_type: str = ""


class AIProviderError(Exception):
    def __init__(self, message: str, error_type: str = "http") -> None:
        super().__init__(message)
        self.error_type = error_type


class DeepSeekSolver:
    """调用多家 OpenAI 兼容服务，并生成经过校验的 OCS 答案。"""

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport = transport
        self._sleep = sleep_fn

    def build_messages(
        self,
        title: str,
        q_type: str,
        options: list[str],
        course_hint: str = "",
        images: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        type_names = {
            "single": "单选题",
            "multiple": "多选题",
            "judgement": "判断题",
            "completion": "填空题",
            "unknown": "题目",
        }
        q_label = type_names.get(q_type, "题目")
        system_prompt = (
            "你是一个严谨的高校课程答题与知识点解析助手。"
            "你需要根据题目与选项给出准确答案、诚实的置信度评估和清晰的中文解析。\n"
            "重要规则：\n"
            "1. 如果题目缺少图片/图表/上下文、存在歧义或你没有把握，请将 uncertain 设为 true，并把 confidence 设为低于 0.75，并在 uncertainty_reason 中说明原因。\n"
            "2. 有选项时，必须通过 selected_indices（从 0 开始的整数数组）指定正确选项索引；单选题与判断题只能有 1 个索引，多选题可以有多个索引。\n"
            "3. 必须严格输出一个 JSON 对象，不要附加额外解释文字，字段如下：\n"
            "{\n"
            '  "selected_indices": [0],\n'
            '  "answer_text": "如果是填空题或无选项判断题请填写具体答案，多个空用#分隔",\n'
            '  "confidence": 0.95,\n'
            '  "uncertain": false,\n'
            '  "uncertainty_reason": "",\n'
            '  "explanation": "简洁准确的解题思路与知识点说明（用于人工提交前核对）"\n'
            "}"
        )

        user_lines = []
        if course_hint.strip():
            user_lines.append(f"课程背景：{course_hint.strip()}")
        user_lines.append(f"题型：{q_label}")
        user_lines.append(f"题干：{title.strip()}")
        if options:
            user_lines.append("选项列表（索引从 0 开始）：")
            for idx, opt in enumerate(options):
                letter = chr(65 + idx) if idx < 26 else str(idx)
                user_lines.append(f"[{idx}] ({letter}) {opt}")
        else:
            user_lines.append("（本题无选项列表，请按填空题或判断题直接给出 answer_text）")

        image_list = images or []
        if image_list:
            system_prompt += (
                "\n图片题补充规则：文字中的[图片N]与随附图片顺序一一对应。"
                "先读取图片标题、坐标轴、单位、图例、数据标签和选项内容；"
                "不得猜测看不清或缺失的图片，无法辨认时必须返回 uncertain=true。"
            )
            user_lines.append(
                f"本题包含 {len(image_list)} 张图片，请结合[图片N]占位符逐张分析。"
            )
            content: list[dict[str, Any]] = [
                {"type": "text", "text": "\n".join(user_lines)}
            ]
            content.extend(
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url},
                }
                for image_data_url in image_list
            )
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ]

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(user_lines)},
        ]

    def apply_anti_fast_delay(
        self, elapsed_seconds: float, min_delay: float, max_delay: float
    ) -> float:
        """Sleep remaining time so total per-question time is at least random(min, max)."""
        low = max(0.0, float(min_delay))
        high = max(low, float(max_delay))
        if high <= 0.0:
            return 0.0
        target = random.uniform(low, high)
        remaining = target - max(0.0, elapsed_seconds)
        if remaining > 0:
            self._sleep(remaining)
            return remaining
        return 0.0

    def solve(
        self,
        *,
        title: str,
        q_type: str,
        options: list[str],
        settings: AppSettings,
        images: list[str] | None = None,
        enforce_delay: bool = True,
        provider_override: str | None = None,
        model_override: str | None = None,
        thinking_override: str | None = None,
        reasoning_effort_override: str | None = None,
        base_url_override: str | None = None,
        api_key_override: str | None = None,
    ) -> SolveResult:
        start = time.monotonic()
        provider_id = provider_override or settings.api_provider
        provider = get_provider(provider_id)
        connection = settings.connection_for(provider.id)
        model = (model_override or connection.model).strip()
        base_url = (base_url_override or connection.base_url).strip()
        api_key = (
            api_key_override if api_key_override is not None else connection.api_key
        ).strip()
        thinking_mode = thinking_override or settings.thinking_mode
        reasoning_effort = reasoning_effort_override or settings.reasoning_effort
        image_list = images or []
        model_capability = provider.model_for(model)

        if not api_key:
            return self._failure_result(
                settings=settings,
                start=start,
                model=model,
                reason=f"尚未配置 {provider.label} API Key",
                error="missing_api_key",
                error_type="config",
                enforce_delay=enforce_delay,
                explanation=f"请先在控制台配置 {provider.api_key_env} 后再试。",
            )
        if image_list and not model_capability.vision:
            return self._failure_result(
                settings=settings,
                start=start,
                model=model,
                reason=f"模型 {model} 未声明视觉能力，无法处理图片题",
                error="vision_unsupported",
                error_type="vision_unsupported",
                enforce_delay=enforce_delay,
                explanation="请切换到支持图片输入的模型，或改用纯文字题。",
            )
        if len(image_list) > model_capability.max_images:
            return self._failure_result(
                settings=settings,
                start=start,
                model=model,
                reason=f"模型 {model} 单题最多支持 {model_capability.max_images} 张图片",
                error="image_count",
                error_type="image_count",
                enforce_delay=enforce_delay,
            )

        messages = self.build_messages(
            title=title,
            q_type=q_type,
            options=options,
            course_hint=settings.course_hint,
            images=image_list,
        )
        endpoint, payload, _ = build_chat_request(
            provider.id,
            base_url,
            model,
            messages,
            thinking_mode,
            reasoning_effort,
            has_images=bool(image_list),
        )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            raw_content, reasoning_content = self._request_chat(
                endpoint=endpoint,
                headers=headers,
                payload=payload,
                provider_label=provider.label,
                stream=bool(payload.get("stream")),
            )
            parsed = extract_json_object(raw_content)
        except AIProviderError as exc:
            return self._failure_result(
                settings=settings,
                start=start,
                model=model,
                reason=str(exc),
                error=str(exc),
                error_type=exc.error_type,
                enforce_delay=enforce_delay,
                explanation=locals().get("raw_content", ""),
            )
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            message = f"解析 {provider.label} 返回结果失败：{exc}"
            return self._failure_result(
                settings=settings,
                start=start,
                model=model,
                reason=message,
                error=str(exc),
                error_type="parse",
                enforce_delay=enforce_delay,
                explanation=locals().get("raw_content", ""),
            )

        result = self._validate_parsed(
            parsed=parsed,
            reasoning_content=reasoning_content,
            q_type=q_type,
            options=options,
            settings=settings,
            elapsed_ms=0,
            model=model,
        )
        if enforce_delay:
            self.apply_anti_fast_delay(
                time.monotonic() - start,
                settings.min_delay_seconds,
                settings.max_delay_seconds,
            )
        result.elapsed_ms = int((time.monotonic() - start) * 1000)
        return result

    def _failure_result(
        self,
        *,
        settings: AppSettings,
        start: float,
        model: str,
        reason: str,
        error: str,
        error_type: str,
        enforce_delay: bool,
        explanation: str = "",
    ) -> SolveResult:
        if enforce_delay:
            self.apply_anti_fast_delay(
                time.monotonic() - start,
                settings.min_delay_seconds,
                settings.max_delay_seconds,
            )
        return SolveResult(
            answer="",
            selected_indices=[],
            confidence=0.0,
            uncertain=True,
            uncertainty_reason=reason,
            explanation=explanation,
            model=model,
            elapsed_ms=int((time.monotonic() - start) * 1000),
            error=error,
            error_type=error_type,
        )

    def _request_chat(
        self,
        *,
        endpoint: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        provider_label: str,
        stream: bool,
    ) -> tuple[str, str]:
        try:
            with httpx.Client(
                timeout=httpx.Timeout(60.0, connect=10.0),
                transport=self._transport,
            ) as client:
                if stream:
                    with client.stream(
                        "POST", endpoint, headers=headers, json=payload
                    ) as response:
                        self._raise_for_status(response, provider_label)
                        return self._parse_stream_response(response, provider_label)
                response = client.post(endpoint, headers=headers, json=payload)
                self._raise_for_status(response, provider_label)
                return self._parse_message_payload(response.json(), provider_label)
        except AIProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise AIProviderError(
                f"调用 {provider_label} API 超时：{exc}", "timeout"
            ) from exc
        except httpx.RequestError as exc:
            raise AIProviderError(
                f"连接 {provider_label} API 失败：{exc}", "network"
            ) from exc
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise AIProviderError(
                f"解析 {provider_label} API 响应失败：{exc}", "parse"
            ) from exc

    @staticmethod
    def _raise_for_status(response: httpx.Response, provider_label: str) -> None:
        if not response.is_error:
            return
        response.read()
        detail = response.text.strip()[:500]
        if response.status_code in (401, 403):
            error_type = "auth"
            prefix = "API Key 无效或没有权限"
        elif response.status_code == 429:
            error_type = "rate_limit"
            prefix = "API 请求受到限流"
        else:
            error_type = "http"
            prefix = "API 请求失败"
        message = (
            f"{provider_label} {prefix}（HTTP {response.status_code}）"
            + (f"：{detail}" if detail else "")
        )
        raise AIProviderError(message, error_type)

    @classmethod
    def _parse_message_payload(
        cls, body: dict[str, Any], provider_label: str
    ) -> tuple[str, str]:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AIProviderError(f"{provider_label} 响应缺少 choices", "parse")
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") or first.get("delta") or {}
        if not isinstance(message, dict):
            raise AIProviderError(f"{provider_label} 响应缺少有效 message", "parse")
        content = cls._text_content(message.get("content"))
        reasoning = cls._text_content(message.get("reasoning_content"))
        if not content and not reasoning:
            raise AIProviderError(f"{provider_label} 未返回答案内容", "parse")
        return content, reasoning

    @classmethod
    def _parse_stream_response(
        cls, response: httpx.Response, provider_label: str
    ) -> tuple[str, str]:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        for line in response.iter_lines():
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data:
                continue
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                raise AIProviderError(
                    f"{provider_label} 流式响应包含非法 JSON：{data[:160]}", "parse"
                ) from exc
            choices = chunk.get("choices") if isinstance(chunk, dict) else None
            if not isinstance(choices, list) or not choices:
                continue
            first = choices[0] if isinstance(choices[0], dict) else {}
            delta = first.get("delta") or first.get("message") or {}
            if not isinstance(delta, dict):
                continue
            content_parts.append(cls._text_content(delta.get("content")))
            reasoning_parts.append(cls._text_content(delta.get("reasoning_content")))
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        if not content and not reasoning:
            raise AIProviderError(f"{provider_label} 流式响应未包含答案", "parse")
        return content, reasoning

    @staticmethod
    def _text_content(value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return ""

    def list_models(
        self, settings: AppSettings, provider_override: str | None = None
    ) -> list[str]:
        provider = get_provider(provider_override or settings.api_provider)
        connection = settings.connection_for(provider.id)
        if not connection.api_key.strip():
            raise AIProviderError(f"尚未配置 {provider.label} API Key", "config")
        endpoint = build_models_request(provider.id, connection.base_url)
        headers = {"Authorization": f"Bearer {connection.api_key.strip()}"}
        try:
            with httpx.Client(
                timeout=httpx.Timeout(20.0, connect=10.0),
                transport=self._transport,
            ) as client:
                response = client.get(endpoint, headers=headers)
                self._raise_for_status(response, provider.label)
                body = response.json()
        except AIProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise AIProviderError(
                f"获取 {provider.label} 模型列表超时", "timeout"
            ) from exc
        except httpx.RequestError as exc:
            raise AIProviderError(
                f"连接 {provider.label} 失败：{exc}", "network"
            ) from exc
        except ValueError as exc:
            raise AIProviderError(
                f"{provider.label} 模型列表不是有效 JSON", "parse"
            ) from exc

        items = body.get("data", body.get("models", [])) if isinstance(body, dict) else []
        if not isinstance(items, list):
            raise AIProviderError(f"{provider.label} 模型列表格式不受支持", "parse")
        model_ids: list[str] = []
        for item in items:
            if isinstance(item, dict):
                model_id = item.get("id") or item.get("name")
            else:
                model_id = item
            if (
                isinstance(model_id, str)
                and model_id.strip()
                and model_id not in model_ids
            ):
                model_ids.append(model_id.strip())
        return model_ids

    @staticmethod
    def _validate_parsed(
        *,
        parsed: dict[str, Any],
        reasoning_content: str,
        q_type: str,
        options: list[str],
        settings: AppSettings,
        elapsed_ms: int,
        model: str,
    ) -> SolveResult:
        raw_conf = parsed.get("confidence", 0.5)
        try:
            confidence = max(0.0, min(1.0, float(raw_conf)))
        except (TypeError, ValueError):
            confidence = 0.5

        uncertain = bool(parsed.get("uncertain", False))
        uncertainty_reason = str(parsed.get("uncertainty_reason") or "").strip()
        explanation = str(parsed.get("explanation") or "").strip()
        if reasoning_content and reasoning_content.strip() not in explanation:
            if explanation:
                explanation = f"{explanation}\n\n[深度思考]\n{reasoning_content.strip()}"
            else:
                explanation = reasoning_content.strip()

        answer_text = str(parsed.get("answer_text") or "").strip()
        raw_indices = parsed.get("selected_indices")
        valid_indices: list[int] = []
        if isinstance(raw_indices, list) and options:
            for item in raw_indices:
                try:
                    idx = int(item)
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < len(options) and idx not in valid_indices:
                    valid_indices.append(idx)

        if options and not valid_indices and answer_text:
            valid_indices = _match_fallback_indices(answer_text, options)

        final_answer = ""
        if options:
            if q_type in ("single", "judgement") and len(valid_indices) > 1:
                uncertain = True
                if not uncertainty_reason:
                    uncertainty_reason = "单选题/判断题返回了多个候选选项"
                valid_indices = valid_indices[:1]
            if valid_indices:
                final_answer = "#".join(options[i] for i in valid_indices)
            else:
                uncertain = True
                if not uncertainty_reason:
                    uncertainty_reason = "AI 未能匹配到有效选项"
        else:
            if q_type == "judgement":
                low = answer_text.lower()
                if low in ("对", "正确", "true", "t", "√", "yes", "1"):
                    final_answer = "对"
                elif low in ("错", "错误", "false", "f", "×", "no", "0"):
                    final_answer = "错"
                else:
                    final_answer = answer_text
            else:
                final_answer = answer_text

        if not final_answer:
            uncertain = True
            if not uncertainty_reason:
                uncertainty_reason = "AI 未返回有效答案"

        if confidence < settings.confidence_threshold:
            uncertain = True
            if not uncertainty_reason:
                uncertainty_reason = (
                    f"AI 置信度 ({confidence:.0%}) 低于设定阈值 "
                    f"({settings.confidence_threshold:.0%})"
                )

        return SolveResult(
            answer=final_answer,
            selected_indices=valid_indices,
            confidence=confidence,
            uncertain=uncertain,
            uncertainty_reason=uncertainty_reason,
            explanation=explanation,
            model=model,
            elapsed_ms=elapsed_ms,
        )


AISolver = DeepSeekSolver
