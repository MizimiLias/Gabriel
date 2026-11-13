"""Channel-neutral assembly of the per-message runtime reminder block.

Channel adapters (the Web controller, the QQ handler, future integrations) own the
decision of *which* extra lines a reminder carries. This module only knows how to
sanitize an untrusted fragment and how to wrap the finished body in exactly one
``<system_reminder>`` block.
"""

from collections.abc import Sequence
from datetime import datetime
from zoneinfo import ZoneInfo

from app.schemas.content import (
    SYSTEM_REMINDER_PREFIX,
    SYSTEM_REMINDER_SUFFIX,
    ContentPart,
    TextPart,
)

_WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

# Defensive ceiling for a whole adapter-supplied line. Adapters apply their own
# tighter per-field limits; this only stops an unbounded line from reaching the model.
_MAX_REMINDER_LINE_CHARS = 512


def sanitize_reminder_field(value: object, *, max_chars: int) -> str:
    """Flatten an untrusted attribute into one safe reminder fragment.

    Whitespace is collapsed, non-printable characters and angle brackets are
    dropped (so a value cannot close the reminder tag), and the result is
    truncated to ``max_chars`` with an ellipsis.
    """

    if not isinstance(value, str):
        return ""
    collapsed = " ".join(value.split())
    cleaned = "".join(character for character in collapsed if character.isprintable())
    cleaned = cleaned.replace("<", "").replace(">", "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 1].rstrip()}…"


def append_runtime_reminder(
    contents: Sequence[ContentPart],
    timezone: str,
    *,
    extra_lines: Sequence[str] = (),
) -> list[ContentPart]:
    """Append one persisted runtime reminder block to a caller's content parts.

    Args:
        contents: Fully assembled user-provided content parts.
        timezone: IANA timezone used to render the current time.
        extra_lines: Adapter-supplied lines appended after the clock line. Each
            line is sanitized again here so no adapter can break the tag.

    Returns:
        A new list containing the original parts followed by one reminder block.
    """

    now = datetime.now(ZoneInfo(timezone))
    lines = [
        f"Current datetime: {now.isoformat(timespec='seconds')} ({timezone}), "
        f"Weekday: {_WEEKDAY_NAMES[now.weekday()]}"
    ]
    for line in extra_lines:
        cleaned = sanitize_reminder_field(line, max_chars=_MAX_REMINDER_LINE_CHARS)
        if cleaned:
            lines.append(cleaned)

    body = "\n".join(lines)
    reminder = TextPart(text=f"{SYSTEM_REMINDER_PREFIX}{body}{SYSTEM_REMINDER_SUFFIX}")
    return [*contents, reminder]
