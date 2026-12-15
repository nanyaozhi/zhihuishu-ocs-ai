"""OCS 图片题附件校验、标识和缓存文本处理。"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from dataclasses import dataclass
from typing import Any

MAX_IMAGES_PER_QUESTION = 4
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 15 * 1024 * 1024
DATA_URL_RE = re.compile(
    r"^data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=\r\n]+)$",
    re.IGNORECASE,
)
IMAGE_URL_RE = re.compile(
    r"https?://[^\s<>\"']+?\.(?:png|jpe?g|webp)(?:\?[^\s<>\"']*)?",
    re.IGNORECASE,
)
IMAGE_PLACEHOLDER_RE = re.compile(r"\[图片(\d+)\]")


class ImageValidationError(ValueError):
    def __init__(self, message: str, error_type: str = "image_invalid") -> None:
        super().__init__(message)
        self.error_type = error_type


@dataclass(frozen=True)
class ImageAttachment:
    mime: str
    data: bytes
    sha256: str

    @property
    def size(self) -> int:
        return len(self.data)

    @property
    def extension(self) -> str:
        return {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[self.mime]

    @property
    def filename(self) -> str:
        return f"{self.sha256}.{self.extension}"

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime};base64,{encoded}"

    def to_metadata(self) -> dict[str, Any]:
        return {
            "file": self.filename,
            "mime": self.mime,
            "size": self.size,
            "sha256": self.sha256,
        }


def _validate_magic(mime: str, data: bytes) -> bool:
    if mime == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if mime == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if mime == "image/webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return False


def parse_image_payload(raw: Any) -> list[ImageAttachment]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ImageValidationError("images 必须是 OCS 返回的 Base64 图片数组")
    if len(raw) > MAX_IMAGES_PER_QUESTION:
        raise ImageValidationError(
            f"每题最多支持 {MAX_IMAGES_PER_QUESTION} 张图片", "image_count"
        )

    attachments: list[ImageAttachment] = []
    total_bytes = 0
    for index, item in enumerate(raw, 1):
        if not isinstance(item, str):
            raise ImageValidationError(f"第 {index} 张图片不是有效的 Base64 数据")
        match = DATA_URL_RE.fullmatch(item.strip())
        if not match:
            raise ImageValidationError(
                f"第 {index} 张图片格式无效；请开启 OCS 图片题优化，仅支持 PNG/JPEG/WebP Base64"
            )
        mime = match.group(1).lower()
        encoded = re.sub(r"\s+", "", match.group(2))
        if len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4 + 4:
            raise ImageValidationError(
                f"第 {index} 张图片超过 {MAX_IMAGE_BYTES // 1024 // 1024}MB 限制",
                "image_too_large",
            )
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ImageValidationError(f"第 {index} 张图片 Base64 解码失败") from exc
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise ImageValidationError(
                f"第 {index} 张图片为空或超过大小限制", "image_too_large"
            )
        if not _validate_magic(mime, data):
            raise ImageValidationError(f"第 {index} 张图片声明格式与实际内容不一致")
        total_bytes += len(data)
        if total_bytes > MAX_TOTAL_IMAGE_BYTES:
            raise ImageValidationError("题目图片总大小超过 15MB 限制", "image_too_large")
        attachments.append(
            ImageAttachment(
                mime=mime,
                data=data,
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    return attachments


def contains_image_reference(text: str) -> bool:
    return bool(IMAGE_URL_RE.search(text) or re.search(r"<img\b", text, re.IGNORECASE))


def has_missing_images(
    original_title: str,
    original_options: list[str],
    prompt_title: str,
    prompt_options: list[str],
    image_count: int,
) -> bool:
    """检测原题含图片但未上传，或转换后仍残留图片 URL 的情况。"""
    if contains_image_reference(prompt_title) or any(
        contains_image_reference(option) for option in prompt_options
    ):
        return True
    if image_count == 0:
        return contains_image_reference(original_title) or any(
            contains_image_reference(option) for option in original_options
        )
    return False


def build_image_cache_parts(
    title: str, options: list[str], attachments: list[ImageAttachment]
) -> tuple[str, list[str]]:
    """把图片占位符替换为内容摘要，使缓存区分同文不同图。"""
    if not attachments:
        return title, options
    used_indices: set[int] = set()

    def replace(text: str) -> str:
        def substitute(match: re.Match[str]) -> str:
            index = int(match.group(1))
            if 1 <= index <= len(attachments):
                used_indices.add(index)
                return f"[IMAGE:{attachments[index - 1].sha256}]"
            return match.group(0)

        return IMAGE_PLACEHOLDER_RE.sub(substitute, text)

    hashed_title = replace(title)
    hashed_options = [replace(option) for option in options]
    unreferenced = [
        attachment.sha256
        for index, attachment in enumerate(attachments, 1)
        if index not in used_indices
    ]
    if unreferenced:
        hashed_title += "\n[IMAGE_ATTACHMENTS:" + ",".join(unreferenced) + "]"
    return hashed_title, hashed_options