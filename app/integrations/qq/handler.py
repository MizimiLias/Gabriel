"""QQ-specific identity, sender attribution, and reply limits."""

from app.domain.session import SessionSource
from app.domain.turn import TurnOptions
from app.integrations.channel import (
    ChannelInboundMessage,
    ChatChannelHandler,
    EventStoreScope,
    ServiceScope,
    SessionIdentity,
    format_sender_line,
    resolve_session_id,
)

QQ_REPLY_LIMITS = {
    SessionSource.QQ_C2C: 4,
    SessionSource.QQ_GROUP: 5,
}


def resolve_qq_session(app_id: str, source: SessionSource, conversation_id: str) -> SessionIdentity:
    """Resolve a QQ C2C user or group into a stable Gabriel session."""

    if source not in QQ_REPLY_LIMITS:
        raise ValueError(f"Unsupported QQ session source: {source}")
    external_key = f"{app_id}:{conversation_id}"
    return SessionIdentity(
        session_id=resolve_session_id(source, external_key),
        external_key=external_key,
    )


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
        turn_options: TurnOptions,
    ) -> None:
        super().__init__(
            app_timezone=app_timezone,
            service_scope=service_scope,
            event_store_scope=event_store_scope,
            turn_options=turn_options,
        )
        self._app_id = app_id

    async def _resolve_identity(self, message: ChannelInboundMessage) -> SessionIdentity:
        return resolve_qq_session(self._app_id, message.source, message.conversation_id)

    def _sender_line(self, message: ChannelInboundMessage) -> str | None:
        if message.source != SessionSource.QQ_GROUP:
            return None
        return format_sender_line(message, id_label="openid")


__all__ = ["QQMessageHandler", "resolve_qq_session"]
