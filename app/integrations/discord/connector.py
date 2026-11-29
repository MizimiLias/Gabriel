"""Discord gateway connector and SDK adapter.

The process opens an outbound Gateway WebSocket, so no public callback URL is
needed. Only DMs and guild messages that mention the bot are handled; the
privileged ``message_content`` intent stays disabled.
"""

from collections.abc import Callable
from typing import Protocol

import discord
import structlog

from app.integrations.channel import ReplyFunction
from app.integrations.discord.handler import DiscordMessageHandler
from app.integrations.discord.mapping import classify_source, to_channel_message

logger = structlog.get_logger(__name__)


class DiscordClient(Protocol):
    """The client lifecycle used by the connector."""

    async def start(self, token: str) -> None: ...

    async def close(self) -> None: ...


def _build_intents() -> discord.Intents:
    """Return the least-privilege intents needed for DMs and guild mentions."""

    intents = discord.Intents.none()
    intents.guilds = True
    intents.guild_messages = True
    intents.dm_messages = True
    return intents


class DiscordBotClient(discord.Client):
    """Translate Discord DMs and guild mentions into channel-neutral messages."""

    def __init__(self, handler: DiscordMessageHandler, *, proxy: str | None = None) -> None:
        super().__init__(
            intents=_build_intents(),
            proxy=proxy,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self._handler = handler
        self._bot_user_id: int | None = None

    async def on_ready(self) -> None:
        self._bot_user_id = self.user.id if self.user is not None else None
        logger.info("discord_bot_ready", user=str(self.user) if self.user is not None else None)

    async def on_message(self, message: discord.Message) -> None:
        bot_user_id = self._bot_user_id
        if bot_user_id is None:
            return
        if message.author.bot or message.webhook_id is not None:
            return

        try:
            source = classify_source(
                is_direct=message.channel.type is discord.ChannelType.private,
                in_guild=message.guild is not None,
                bot_mentioned=any(user.id == bot_user_id for user in message.mentions),
            )
            if source is None:
                return

            await self._handler.handle(
                to_channel_message(
                    source=source,
                    event_id=str(message.id),
                    conversation_id=str(message.channel.id),
                    content=message.content or "",
                    bot_user_id=bot_user_id,
                    attachments=message.attachments,
                    sender_name=message.author.display_name,
                    sender_id=str(message.author.id),
                    reply=self._reply_callback(message),
                )
            )
        except Exception:
            logger.exception("discord_message_failed", message_id=str(message.id))

    @staticmethod
    def _reply_callback(message: discord.Message) -> ReplyFunction:
        async def reply(content: str, _sequence: int) -> object:
            return await message.reply(content)

        return reply


def _build_client(handler: DiscordMessageHandler, proxy: str | None = None) -> DiscordClient:
    return DiscordBotClient(handler, proxy=proxy)


class DiscordBotConnector:
    """Own one outbound Discord Gateway connection."""

    name = "discord"

    def __init__(
        self,
        *,
        token: str,
        proxy: str | None,
        handler: DiscordMessageHandler,
        client_factory: Callable[
            [DiscordMessageHandler, str | None], DiscordClient
        ] = _build_client,
    ) -> None:
        self._token = token
        self._proxy = proxy
        self._handler = handler
        self._client_factory = client_factory
        self._client: DiscordClient | None = None

    async def run(self) -> None:
        """Connect to Discord and wait for the Gateway connection to terminate."""

        # A closed discord.Client cannot be reused, so every supervised run gets
        # a fresh client from the factory.
        client = self._client_factory(self._handler, self._proxy)
        self._client = client
        try:
            await client.start(self._token)
        finally:
            await self.close()

    async def close(self) -> None:
        """Close the Gateway connection; safe to call more than once."""

        client = self._client
        if client is None:
            return
        self._client = None
        try:
            await client.close()
        except Exception as exc:
            logger.warning("discord_close_failed", error_type=type(exc).__name__)


__all__ = [
    "DiscordBotClient",
    "DiscordBotConnector",
    "DiscordClient",
]
