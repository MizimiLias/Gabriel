"""Convert between persisted content parts and LangChain messages."""

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from app.domain.content import (
    ImageURLPart,
    StoredContentPart,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)


def content_parts_for_model(parts: Sequence[StoredContentPart]) -> list[str | dict[Any, Any]]:
    """Project stored text/image parts into the content array accepted by a model."""

    return [
        part.model_dump(mode="json") for part in parts if isinstance(part, (TextPart, ImageURLPart))
    ]


def parts_from_trace_message(message: AIMessage | ToolMessage) -> list[StoredContentPart]:
    """Convert one intermediate agent message into persisted content parts."""

    if isinstance(message, ToolMessage):
        return [
            ToolResultPart(
                tool_call_id=message.tool_call_id,
                name=message.name or "",
                content=message.text,
                is_error=message.status == "error",
            )
        ]

    parts: list[StoredContentPart] = []
    if message.text.strip():
        parts.append(TextPart(text=message.text))
    for call in message.tool_calls:
        if not call["id"]:
            raise ValueError("Tool call is missing an id.")
        parts.append(ToolCallPart(id=call["id"], name=call["name"], args=call["args"]))
    return parts
