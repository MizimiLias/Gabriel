"""Pure Discord payload mapping.

This module deliberately does not import ``discord`` so the mapping can be tested
without the SDK's runtime objects.
"""

import re
from collections.abc import Iterable

from app.domain.session import SessionSource
from app.integrations.channel import ChannelInboundMessage, ReplyFunction, image_urls

_MENTION_PATTERN = r"<@!?{bot_user_id}>"


def strip_bot_mention(content: str, bot_user_id: int) -> str:
    """Remove this bot's user mention and surrounding whitespace."""

    return re.sub(_MENTION_PATTERN.format(bot_user_id=bot_user_id), "", content).strip()


def classify_source(
    *, is_direct: bool, in_guild: bool, bot_mentioned: bool
) -> SessionSource | None:
    """Return the session source for a message, or ``None`` when it is ignored."""

    if is_direct:
        return SessionSource.DISCORD_C2C
    if in_guild and bot_mentioned:
        return SessionSource.DISCORD_GROUP
    return None


def to_channel_message(
    *,
    source: SessionSource,
    event_id: str,
    conversation_id: str,
    content: str,
    bot_user_id: int,
    attachments: Iterable[object],
    sender_name: str | None,
    sender_id: str | None,
    reply: ReplyFunction,
) -> ChannelInboundMessage:
    """Convert one accepted Discord message into the channel-neutral shape."""

    text = strip_bot_mention(content, bot_user_id)
    return ChannelInboundMessage(
        source=source,
        event_id=event_id,
        conversation_id=conversation_id,
        text_parts=(text,) if text else (),
        image_urls=image_urls(attachments),
        reply=reply,
        sender_name=sender_name,
        sender_id=sender_id,
    )


__all__ = ["classify_source", "strip_bot_mention", "to_channel_message"]
