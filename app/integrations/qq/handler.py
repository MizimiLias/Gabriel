"""QQ-specific identity, sender attribution, and reply limits."""

from app.entities.chat_session import SessionSource
from app.integrations.channel import (
    ChannelInboundMessage,
    ChatChannelHandler,
    EventStoreScope,
    ServiceScope,
    SessionIdentity,
    resolve_session_id,
    split_reply,
)
from app.reminders import sanitize_reminder_field

_MAX_SENDER_NAME_CHARS = 64
_MAX_SENDER_ID_CHARS = 128

QQ_REPLY_LIMITS = {
    SessionSource.QQ_C2C: 4,
    SessionSource.QQ_GROUP: 5,
}

# Backward-compatible aliases for the pre-refactor names.
QQInboundMessage = ChannelInboundMessage
split_qq_reply = split_reply


class QQSessionIdentity(SessionIdentity):
    """Kept as a named type for QQ-specific call sites and tests."""


def resolve_qq_session(
    app_id: str, source: SessionSource, conversation_id: str
) -> QQSessionIdentity:
    """Resolve a QQ C2C user or group into a stable Gabriel session."""

    if source not in QQ_REPLY_LIMITS:
        raise ValueError(f"Unsupported QQ session source: {source}")
    external_key = f"{app_id}:{conversation_id}"
    return QQSessionIdentity(
        session_id=resolve_session_id(source, external_key),
        external_key=external_key,
    )


def _group_sender(
    message: ChannelInboundMessage,
) -> tuple[str | None, str | None]:
    """Only group messages carry per-message sender attribution."""

    if message.source != SessionSource.QQ_GROUP:
        return None, None
    return message.sender_name, message.sender_id


def _qq_sender_line(message: ChannelInboundMessage) -> str | None:
    """Render QQ's group-only sender attribution line for the reminder block."""

    sender_name, sender_id = _group_sender(message)
    name = sanitize_reminder_field(sender_name, max_chars=_MAX_SENDER_NAME_CHARS)
    identifier = sanitize_reminder_field(sender_id, max_chars=_MAX_SENDER_ID_CHARS)
    if name and identifier:
        return f"Sender: {name} (openid: {identifier})"
    if name:
        return f"Sender: {name}"
    if identifier:
        return f"Sender: openid {identifier}"
    return None


class QQMessageHandler(ChatChannelHandler):
    """Route QQ messages through Gabriel's channel-neutral chat service."""

    channel_name = "qq"
    reply_limits = QQ_REPLY_LIMITS

    def __init__(
        self,
        *,
        app_id: str,
        app_timezone: str,
        service_scope: ServiceScope,
        event_store_scope: EventStoreScope,
    ) -> None:
        super().__init__(
            app_timezone=app_timezone,
            service_scope=service_scope,
            event_store_scope=event_store_scope,
        )
        self._app_id = app_id

    async def _resolve_identity(self, message: ChannelInboundMessage) -> SessionIdentity:
        return resolve_qq_session(self._app_id, message.source, message.conversation_id)

    def _sender_line(self, message: ChannelInboundMessage) -> str | None:
        return _qq_sender_line(message)


__all__ = [
    "QQInboundMessage",
    "QQMessageHandler",
    "QQSessionIdentity",
    "resolve_qq_session",
    "split_qq_reply",
]
