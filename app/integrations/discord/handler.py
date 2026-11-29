"""Discord-specific identity, sender attribution, and reply limits."""

from app.entities.chat_session import SessionSource
from app.integrations.channel import (
    ChannelInboundMessage,
    ChatChannelHandler,
    EventStoreScope,
    ServiceScope,
    SessionIdentity,
    format_sender_line,
    resolve_session_id,
)

DISCORD_REPLY_LIMITS = {
    SessionSource.DISCORD_C2C: 4,
    SessionSource.DISCORD_GROUP: 5,
}

# Discord rejects messages longer than 2000 characters; leave a safety margin.
_DISCORD_REPLY_CHARS = 1_900


def resolve_discord_session(source: SessionSource, conversation_id: str) -> SessionIdentity:
    """Resolve one Discord DM, channel, or thread into a stable Gabriel session."""

    if source not in DISCORD_REPLY_LIMITS:
        raise ValueError(f"Unsupported Discord session source: {source}")
    external_key = f"discord:{conversation_id}"
    return SessionIdentity(
        session_id=resolve_session_id(source, external_key),
        external_key=external_key,
    )


class DiscordMessageHandler(ChatChannelHandler):
    """Route Discord DMs and guild mentions through the shared chat service."""

    channel_name = "discord"
    reply_limits = DISCORD_REPLY_LIMITS
    reply_chunk_chars = _DISCORD_REPLY_CHARS

    def __init__(
        self,
        *,
        app_timezone: str,
        service_scope: ServiceScope,
        event_store_scope: EventStoreScope,
    ) -> None:
        super().__init__(
            app_timezone=app_timezone,
            service_scope=service_scope,
            event_store_scope=event_store_scope,
        )

    async def _resolve_identity(self, message: ChannelInboundMessage) -> SessionIdentity:
        return resolve_discord_session(message.source, message.conversation_id)

    def _sender_line(self, message: ChannelInboundMessage) -> str | None:
        if message.source is not SessionSource.DISCORD_GROUP:
            return None
        return format_sender_line(message, id_label="id")


__all__ = [
    "DISCORD_REPLY_LIMITS",
    "DiscordMessageHandler",
    "resolve_discord_session",
]
