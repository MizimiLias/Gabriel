"""Approximate token accounting for the chat context budget.

The configured chat model is OpenAI-compatible but not necessarily OpenAI, so the
``cl100k_base`` tokenizer is an estimate, not the provider's exact count. Thresholds
are configuration values, which leaves room for that error.
"""

import json
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import structlog
from pydantic import BaseModel

logger = structlog.get_logger(__name__)

# Prompt-message framing overhead charged by OpenAI-style chat endpoints.
_MESSAGE_OVERHEAD_TOKENS = 4
# Flat estimate for one image part; the provider bills images separately.
_IMAGE_PART_TOKENS = 85
_CJK_FALLBACK_RATIO = 1.0
_TEXT_FALLBACK_RATIO = 4.0


@lru_cache(maxsize=1)
def _encoding() -> Any | None:
    """Load the tokenizer once; ``None`` means fall back to a character heuristic."""

    try:
        import tiktoken
    except ImportError:  # pragma: no cover - exercised only without the extra
        logger.warning("token_budget_encoding_unavailable", reason="tiktoken_missing")
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # pragma: no cover - network or cache failure
        logger.warning(
            "token_budget_encoding_unavailable",
            reason="encoding_load_failed",
            error_type=type(exc).__name__,
        )
        return None


def count_text_tokens(text: str) -> int:
    """Return an estimated token count for one string."""

    if not text:
        return 0
    encoding = _encoding()
    if encoding is not None:
        return len(encoding.encode(text, disallowed_special=()))
    return _fallback_count(text)


def count_message_tokens(
    role: str, contents: Sequence[dict[str, Any] | BaseModel]
) -> int:
    """Return an estimated token count for one stored message row.

    ``contents`` may hold raw JSONB dicts or already validated part models, since
    repositories hand back either shape.
    """

    total = _MESSAGE_OVERHEAD_TOKENS + count_text_tokens(role)
    for raw_part in contents:
        part = raw_part if isinstance(raw_part, dict) else raw_part.model_dump(mode="json")
        part_type = part.get("type")
        if part_type == "text":
            total += count_text_tokens(str(part.get("text", "")))
        elif part_type == "image_url":
            total += _IMAGE_PART_TOKENS
        elif part_type == "tool_call":
            total += count_text_tokens(str(part.get("name", "")))
            total += count_text_tokens(json.dumps(part.get("args", {}), ensure_ascii=False))
        elif part_type == "tool_result":
            total += count_text_tokens(str(part.get("name", "")))
            total += count_text_tokens(str(part.get("content", "")))
    return total


def _fallback_count(text: str) -> int:
    """Estimate tokens without a tokenizer: CJK characters one each, others per four."""

    cjk = sum(1 for character in text if _is_cjk(character))
    other = len(text) - cjk
    return round(cjk * _CJK_FALLBACK_RATIO + other / _TEXT_FALLBACK_RATIO)


def _is_cjk(character: str) -> bool:
    code = ord(character)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )
