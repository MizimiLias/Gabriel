"""Multimodal chat content parts shared by the API, domain, and persistence layers."""

import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

MAX_INPUT_TEXT_CHARS = 32_000

SYSTEM_REMINDER_PREFIX = "<system_reminder>"
SYSTEM_REMINDER_SUFFIX = "</system_reminder>"
_SYSTEM_REMINDER_RE = re.compile(
    rf"^{re.escape(SYSTEM_REMINDER_PREFIX)}[\s\S]*{re.escape(SYSTEM_REMINDER_SUFFIX)}$"
)


class TextPart(BaseModel):
    """A text content block."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    type: Literal["text"] = "text"
    text: str = Field(min_length=1)


class ImageURL(BaseModel):
    """The URL payload accepted by an image content block."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    url: str = Field(min_length=1, max_length=8_192)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        """Require an absolute HTTP(S) image URL."""

        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Image URL must use http or https.")
        return value


class ImageURLPart(BaseModel):
    """An image content block compatible with OpenAI-style chat payloads."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["image_url"] = "image_url"
    image_url: ImageURL


class ToolCallPart(BaseModel):
    """One tool invocation requested by the model."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["tool_call"] = "tool_call"
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    args: dict[str, Any]


class ToolResultPart(BaseModel):
    """The text result returned by one tool invocation."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str = Field(min_length=1)
    name: str
    content: str
    is_error: bool = False


type ContentPart = Annotated[TextPart | ImageURLPart, Field(discriminator="type")]
type StoredContentPart = Annotated[
    TextPart | ImageURLPart | ToolCallPart | ToolResultPart,
    Field(discriminator="type"),
]

_STORED_PARTS_ADAPTER = TypeAdapter(list[StoredContentPart])


def parse_stored_parts(value: object) -> list[StoredContentPart]:
    """Validate and normalize persisted content parts, including tool traces."""

    return _STORED_PARTS_ADAPTER.validate_python(value)


def dump_content_parts(parts: Sequence[StoredContentPart]) -> list[dict[str, Any]]:
    """Serialize content parts for PostgreSQL JSONB storage."""

    return [part.model_dump(mode="json") for part in parts]


def validate_user_contents(contents: Sequence[ContentPart]) -> None:
    """Reject an inbound turn whose text exceeds the shared input budget."""

    total = sum(len(part.text) for part in contents if isinstance(part, TextPart))
    if total > MAX_INPUT_TEXT_CHARS:
        raise ValueError(f"Text parts exceed the {MAX_INPUT_TEXT_CHARS} character limit.")


def validate_message_parts(role: str, parts: Sequence[StoredContentPart]) -> None:
    """Enforce the role/part combinations that may be persisted."""

    if not parts:
        raise ValueError("A persisted message requires at least one content part.")

    role_value = str(role)
    calls = [part for part in parts if isinstance(part, ToolCallPart)]
    results = [part for part in parts if isinstance(part, ToolResultPart)]

    if role_value in {"system", "user"}:
        if calls or results:
            raise ValueError(f"A {role_value} message cannot contain tool parts.")
        return
    if role_value == "assistant":
        if results:
            raise ValueError("An assistant message cannot contain tool results.")
        call_ids = [call.id for call in calls]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("An assistant message cannot repeat a tool call id.")
        return
    if role_value == "tool":
        if len(parts) != 1 or not isinstance(parts[0], ToolResultPart):
            raise ValueError("A tool message must contain exactly one tool result part.")
        return
    raise ValueError(f"Unsupported message role: {role_value}")


def validate_tool_pairing(rows: Sequence[tuple[str, Sequence[StoredContentPart]]]) -> None:
    """Require every tool result to answer a preceding assistant tool call."""

    pending: set[str] = set()
    for role, parts in rows:
        role_value = str(role)
        if role_value == "assistant":
            pending.update(part.id for part in parts if isinstance(part, ToolCallPart))
        elif role_value == "tool":
            for part in parts:
                if not isinstance(part, ToolResultPart):
                    continue
                if part.tool_call_id not in pending:
                    raise ValueError(f"Tool result {part.tool_call_id} has no preceding tool call.")
                pending.discard(part.tool_call_id)
    if pending:
        raise ValueError(f"Tool calls have no results: {sorted(pending)}")


def is_system_reminder_text(value: str) -> bool:
    """Return whether a text block is an injected runtime reminder."""

    return bool(_SYSTEM_REMINDER_RE.fullmatch(value.strip()))


def plain_text_from_parts(
    parts: Sequence[StoredContentPart],
    *,
    include_system_reminders: bool = False,
) -> str:
    """Extract text blocks from parsed content parts in their stored order.

    Args:
        parts: Parsed content parts.
        include_system_reminders: Whether runtime reminder blocks should be included.

    Returns:
        Text blocks joined by blank lines.
    """

    texts: list[str] = []
    for part in parts:
        if not isinstance(part, TextPart):
            continue
        if not include_system_reminders and is_system_reminder_text(part.text):
            continue
        if part.text.strip():
            texts.append(part.text.strip())
    return "\n\n".join(texts)


def preview_text_from_parts(parts: Sequence[StoredContentPart]) -> str:
    """Return a concise text preview, falling back to an image marker."""

    text = plain_text_from_parts(parts)
    if text:
        return text
    if any(isinstance(part, ImageURLPart) for part in parts):
        return "[Image]"
    return ""


def assistant_text_parts(text: str) -> list[ContentPart]:
    """Build the normal single-text-part representation of an assistant reply."""

    return [TextPart(text=text)]
