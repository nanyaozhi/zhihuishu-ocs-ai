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
    raise ValueError("DeepSeek 返回内容不是有效的 JSON 对象")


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


class DeepSeekSolver:
    """Calls DeepSeek Chat Completions API and produces validated OCS answers."""

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport = transport
        self._sleep = sleep_fn

    def build_messages(
        self, title: str, q_type: str, options: list[str], course_hint: str = ""
    ) -> list[dict[str, str]]:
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
        enforce_delay: bool = True,
    ) -> SolveResult:
        start = time.monotonic()
        if not settings.deepseek_api_key.strip():
            return SolveResult(
                answer="",
                selected_indices=[],
                confidence=0.0,
                uncertain=True,
                uncertainty_reason="尚未配置 DeepSeek API Key",
                explanation="请先在控制台配置 DEEPSEEK_API_KEY 后再试。",
                model=settings.deepseek_model,
                elapsed_ms=int((time.monotonic() - start) * 1000),
                error="missing_api_key",
            )

        base_url = settings.deepseek_base_url.rstrip("/")
        if base_url.endswith("/v1"):
            endpoint = f"{base_url}/chat/completions"
        else:
            endpoint = f"{base_url}/v1/chat/completions"

        messages = self.build_messages(
            title=title,
            q_type=q_type,
            options=options,
            course_hint=settings.course_hint,
        )
        payload: dict[str, Any] = {
            "model": settings.deepseek_model,
            "messages": messages,
        }
        is_legacy_reasoner = "reasoner" in settings.deepseek_model.lower()
        if not is_legacy_reasoner:
            payload["thinking"] = {"type": settings.thinking_mode}
            payload["response_format"] = {"type": "json_object"}
            if settings.thinking_mode == "disabled":
                payload["temperature"] = 0.1

        headers = {
            "Authorization": f"Bearer {settings.deepseek_api_key.strip()}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(60.0, connect=10.0),
                transport=self._transport,
            ) as client:
                resp = client.post(endpoint, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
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
                uncertainty_reason=f"调用 DeepSeek API 失败：{exc}",
                explanation="",
                model=settings.deepseek_model,
                elapsed_ms=int((time.monotonic() - start) * 1000),
                error=str(exc),
            )

        try:
            choice_msg = body["choices"][0]["message"]
            raw_content = choice_msg.get("content") or ""
            reasoning_content = choice_msg.get("reasoning_content") or ""
            parsed = extract_json_object(raw_content)
        except Exception as exc:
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
                uncertainty_reason=f"解析 AI 返回结果失败：{exc}",
                explanation=raw_content if "raw_content" in locals() else "",
                model=settings.deepseek_model,
                elapsed_ms=int((time.monotonic() - start) * 1000),
                error=str(exc),
            )

        result = self._validate_parsed(
            parsed=parsed,
            reasoning_content=reasoning_content,
            q_type=q_type,
            options=options,
            settings=settings,
            elapsed_ms=0,
        )

        if enforce_delay:
            self.apply_anti_fast_delay(
                time.monotonic() - start,
                settings.min_delay_seconds,
                settings.max_delay_seconds,
            )
        result.elapsed_ms = int((time.monotonic() - start) * 1000)
        return result

    @staticmethod
    def _validate_parsed(
        *,
        parsed: dict[str, Any],
        reasoning_content: str,
        q_type: str,
        options: list[str],
        settings: AppSettings,
        elapsed_ms: int,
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
            model=settings.deepseek_model,
            elapsed_ms=elapsed_ms,
        )
