"""DingTalk chatbot message mapping and handler.

The adapter is deliberately split from the SDK: ``to_channel_message`` accepts any
object with the ``ChatbotMessage`` attributes we read, so the mapping is testable
without a live Stream connection.
"""

import asyncio
import re
from typing import Any, Protocol

from app.domain.session import SessionSource
from app.integrations.channel import (
    ChannelInboundMessage,
    ChatChannelHandler,
    ReplyFunction,
    SessionIdentity,
    format_sender_line,
    resolve_session_id,
)

# DingTalk accepts long markdown replies; one message per turn, no chunking.
DINGTALK_REPLY_LIMITS = {
    SessionSource.DINGTALK_C2C: 1,
    SessionSource.DINGTALK_GROUP: 1,
}
_DINGTALK_REPLY_CHARS = 20_000

_TEXT_MESSAGE_TYPES = {"text"}
_RICH_TEXT_MESSAGE_TYPES = {"richText"}
_C2C_CONVERSATION_TYPE = "1"

# DingTalk prefixes group mentions as ``@BotName`` inside the text body.
_MENTION_PATTERN = "@{name}"


class DingTalkChatbot(Protocol):
    """The outbound operations the handler needs from the SDK."""

    def reply_text(self, text: str, incoming_message: Any) -> Any: ...


def _mention_prefix_pattern(mention_name: str) -> re.Pattern[str]:
    return re.compile(rf"^\s*{re.escape(_MENTION_PATTERN.format(name=mention_name))}\s*")


def to_channel_message(
    message: Any,
    *,
    reply: ReplyFunction,
    mention_name: str | None = None,
) -> ChannelInboundMessage:
    """Convert one SDK chatbot message into the channel-neutral shape.

    Supports text and rich-text payloads. Images and files arrive as download codes
    rather than URLs, so V1 reports them as unsupported instead of guessing.
    """

    conversation_type = str(getattr(message, "conversation_type", "") or "")
    if conversation_type == _C2C_CONVERSATION_TYPE:
        source = SessionSource.DINGTALK_C2C
        conversation_id = (
            getattr(message, "sender_staff_id", None)
            or getattr(message, "sender_id", None)
            or getattr(message, "conversation_id", "")
        )
    else:
        source = SessionSource.DINGTALK_GROUP
        conversation_id = str(getattr(message, "conversation_id", ""))

    text_parts = tuple(_text_parts(message, mention_name=mention_name))
    return ChannelInboundMessage(
        source=source,
        event_id=str(getattr(message, "message_id", "")),
        conversation_id=str(conversation_id),
        text_parts=text_parts,
        image_urls=(),
        reply=reply,
        sender_name=getattr(message, "sender_nick", None),
        sender_id=getattr(message, "sender_id", None),
    )


def _text_parts(message: Any, *, mention_name: str | None) -> list[str]:
    message_type = str(getattr(message, "message_type", "") or "")
    if message_type in _RICH_TEXT_MESSAGE_TYPES:
        rich_text = getattr(message, "rich_text_content", None)
        entries = getattr(rich_text, "rich_text_list", None)
        if isinstance(entries, list):
            lines = [
                str(entry.get("text", "")).strip()
                for entry in entries
                if isinstance(entry, dict) and str(entry.get("text", "")).strip()
            ]
            if lines:
                return ["\n".join(lines)]
        return []

    if message_type not in _TEXT_MESSAGE_TYPES:
        return []

    text = getattr(message, "text", None)
    content = str(getattr(text, "content", "") or "")
    if mention_name:
        content = _mention_prefix_pattern(mention_name).sub("", content, count=1)
    return [content] if content.strip() else []


class DingTalkMessageHandler(ChatChannelHandler):
    """Route DingTalk chatbot messages through the shared chat service."""

    channel_name = "dingtalk"
    reply_limits = DINGTALK_REPLY_LIMITS
    reply_chunk_chars = _DINGTALK_REPLY_CHARS

    async def _resolve_identity(self, message: ChannelInboundMessage) -> SessionIdentity:
        external_key = f"dingtalk:{message.conversation_id}"
        return SessionIdentity(
            session_id=resolve_session_id(message.source, external_key),
            external_key=external_key,
        )

    def _sender_line(self, message: ChannelInboundMessage) -> str | None:
        if message.source is not SessionSource.DINGTALK_GROUP:
            return None
        return format_sender_line(message)

    async def handle_chatbot_message(
        self,
        message: Any,
        *,
        chatbot: DingTalkChatbot,
        mention_name: str | None = None,
    ) -> None:
        """Map an SDK message, reply through the session webhook, then process it."""

        async def reply(text: str, _sequence: int) -> object:
            # The SDK's reply helper is blocking ``requests``; keep the loop free.
            return await asyncio.to_thread(chatbot.reply_text, text, message)

        channel_message = to_channel_message(message, reply=reply, mention_name=mention_name)
        await self.handle(channel_message)


__all__ = ["DingTalkMessageHandler", "to_channel_message"]
