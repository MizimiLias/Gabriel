"""Discord payload mapping, client routing, and connector lifecycle tests."""

from types import SimpleNamespace

import discord

from app.entities.chat_session import SessionSource
from app.integrations.channel import ChannelInboundMessage
from app.integrations.discord import mapping
from app.integrations.discord.connector import (
    DiscordBotClient,
    DiscordBotConnector,
    _build_client,
)

BOT_ID = 999


class FakeHandler:
    def __init__(self) -> None:
        self.messages: list[ChannelInboundMessage] = []

    async def handle(self, message: ChannelInboundMessage) -> None:
        self.messages.append(message)


class FakeMessage:
    def __init__(
        self,
        *,
        content: str = "hello",
        channel_type: discord.ChannelType = discord.ChannelType.private,
        guild: object | None = None,
        mentions: tuple[object, ...] = (),
        attachments: tuple[object, ...] = (),
        author_bot: bool = False,
        webhook_id: int | None = None,
        author_id: int = 111,
        author_name: str = "Alice",
        message_id: int = 1,
        channel_id: int = 222,
    ) -> None:
        self.id = message_id
        self.content = content
        self.webhook_id = webhook_id
        self.channel = SimpleNamespace(type=channel_type, id=channel_id)
        self.guild = guild
        self.mentions = list(mentions)
        self.attachments = list(attachments)
        self.author = SimpleNamespace(bot=author_bot, id=author_id, display_name=author_name)
        self.replies: list[str] = []

    async def reply(self, content: str) -> object:
        self.replies.append(content)
        return self


def test_strip_bot_mention_removes_both_mention_forms() -> None:
    assert mapping.strip_bot_mention(f"<@{BOT_ID}> hi", BOT_ID) == "hi"
    assert mapping.strip_bot_mention(f"<@!{BOT_ID}> hi", BOT_ID) == "hi"
    assert mapping.strip_bot_mention("  hi  ", BOT_ID) == "hi"


def test_strip_bot_mention_leaves_other_mentions_alone() -> None:
    other = BOT_ID + 1

    assert mapping.strip_bot_mention(f"<@{other}> hi <@{BOT_ID}>", BOT_ID) == f"<@{other}> hi"


def test_image_urls_keeps_only_non_empty_image_attachments() -> None:
    attachments = [
        SimpleNamespace(content_type="image/png", url="https://cdn/1.png"),
        SimpleNamespace(content_type="application/pdf", url="https://cdn/2.pdf"),
        SimpleNamespace(content_type="image/jpeg", url="   "),
        SimpleNamespace(content_type=None, url="https://cdn/3.png"),
    ]

    assert mapping.image_urls(attachments) == ("https://cdn/1.png",)


def test_classify_source_separates_dm_guild_and_group_dm() -> None:
    assert (
        mapping.classify_source(is_direct=True, in_guild=False, bot_mentioned=False)
        is SessionSource.DISCORD_C2C
    )
    assert (
        mapping.classify_source(is_direct=False, in_guild=True, bot_mentioned=True)
        is SessionSource.DISCORD_GROUP
    )
    assert mapping.classify_source(is_direct=False, in_guild=True, bot_mentioned=False) is None
    assert mapping.classify_source(is_direct=False, in_guild=False, bot_mentioned=False) is None


def test_to_channel_message_builds_the_shared_shape() -> None:
    async def reply(_content: str, _sequence: int) -> object:
        return None

    message = mapping.to_channel_message(
        source=SessionSource.DISCORD_GROUP,
        event_id="event-1",
        conversation_id="channel-1",
        content=f"<@{BOT_ID}> describe",
        bot_user_id=BOT_ID,
        attachments=(SimpleNamespace(content_type="image/png", url="https://cdn/1.png"),),
        sender_name="Alice",
        sender_id="111",
        reply=reply,
    )

    assert message.source is SessionSource.DISCORD_GROUP
    assert message.event_id == "event-1"
    assert message.conversation_id == "channel-1"
    assert message.text_parts == ("describe",)
    assert message.image_urls == ("https://cdn/1.png",)
    assert message.sender_name == "Alice"
    assert message.sender_id == "111"
    assert message.reply is reply


def test_to_channel_message_drops_empty_text() -> None:
    async def reply(_content: str, _sequence: int) -> object:
        return None

    message = mapping.to_channel_message(
        source=SessionSource.DISCORD_C2C,
        event_id="event-1",
        conversation_id="dm-1",
        content=f"<@{BOT_ID}>",
        bot_user_id=BOT_ID,
        attachments=(),
        sender_name=None,
        sender_id=None,
        reply=reply,
    )

    assert message.text_parts == ()


async def test_on_message_ignores_bots_and_webhooks() -> None:
    handler = FakeHandler()
    client = DiscordBotClient(handler)
    client._bot_user_id = BOT_ID

    await client.on_message(FakeMessage(author_bot=True))
    await client.on_message(FakeMessage(webhook_id=123))

    assert handler.messages == []


async def test_on_message_ignores_until_the_bot_identity_is_known() -> None:
    handler = FakeHandler()
    client = DiscordBotClient(handler)

    await client.on_message(FakeMessage())

    assert handler.messages == []


async def test_on_message_accepts_a_dm_without_a_mention() -> None:
    handler = FakeHandler()
    client = DiscordBotClient(handler)
    client._bot_user_id = BOT_ID
    message = FakeMessage(channel_type=discord.ChannelType.private, guild=None)

    await client.on_message(message)

    assert len(handler.messages) == 1
    captured = handler.messages[0]
    assert captured.source is SessionSource.DISCORD_C2C
    assert captured.event_id == "1"
    assert captured.conversation_id == "222"
    assert captured.text_parts == ("hello",)

    await captured.reply("answer", 1)
    assert message.replies == ["answer"]


async def test_on_message_requires_a_mention_in_a_guild_channel() -> None:
    handler = FakeHandler()
    client = DiscordBotClient(handler)
    client._bot_user_id = BOT_ID

    await client.on_message(FakeMessage(channel_type=discord.ChannelType.text, guild=object()))
    assert handler.messages == []

    mentioned = FakeMessage(
        content=f"<@{BOT_ID}> hello",
        channel_type=discord.ChannelType.text,
        guild=object(),
        mentions=(SimpleNamespace(id=BOT_ID),),
    )
    await client.on_message(mentioned)

    assert len(handler.messages) == 1
    captured = handler.messages[0]
    assert captured.source is SessionSource.DISCORD_GROUP
    assert captured.text_parts == ("hello",)
    assert captured.sender_name == "Alice"
    assert captured.sender_id == "111"


async def test_on_message_ignores_group_dms() -> None:
    handler = FakeHandler()
    client = DiscordBotClient(handler)
    client._bot_user_id = BOT_ID

    await client.on_message(FakeMessage(channel_type=discord.ChannelType.group, guild=None))

    assert handler.messages == []


async def test_on_message_forwards_image_attachments() -> None:
    handler = FakeHandler()
    client = DiscordBotClient(handler)
    client._bot_user_id = BOT_ID
    message = FakeMessage(
        content="describe",
        attachments=(
            SimpleNamespace(content_type="image/png", url="https://cdn/1.png"),
            SimpleNamespace(content_type="application/pdf", url="https://cdn/2.pdf"),
        ),
    )

    await client.on_message(message)

    assert handler.messages[0].image_urls == ("https://cdn/1.png",)


async def test_on_message_survives_a_handler_failure() -> None:
    class FailingHandler:
        async def handle(self, _message: ChannelInboundMessage) -> None:
            raise RuntimeError("boom")

    client = DiscordBotClient(FailingHandler())  # type: ignore[arg-type]
    client._bot_user_id = BOT_ID

    await client.on_message(FakeMessage())


class FakeClient:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.closed = 0

    async def start(self, token: str) -> None:
        self.started.append(token)

    async def close(self) -> None:
        self.closed += 1


async def test_connector_starts_and_closes_a_fresh_client() -> None:
    handler = FakeHandler()
    fake_client = FakeClient()
    seen: dict[str, object] = {}

    def client_factory(passed_handler: FakeHandler, passed_proxy: str | None) -> FakeClient:
        seen["handler"] = passed_handler
        seen["proxy"] = passed_proxy
        return fake_client

    connector = DiscordBotConnector(
        token="token",
        proxy="http://127.0.0.1:7897",
        handler=handler,  # type: ignore[arg-type]
        client_factory=client_factory,  # type: ignore[arg-type]
    )

    await connector.run()

    assert fake_client.started == ["token"]
    assert fake_client.closed == 1
    assert seen["handler"] is handler
    assert seen["proxy"] == "http://127.0.0.1:7897"

    await connector.close()
    assert fake_client.closed == 1


def test_build_client_uses_minimal_intents_proxy_and_safe_mentions() -> None:
    client = _build_client(FakeHandler(), "http://127.0.0.1:7897")  # type: ignore[arg-type]

    assert client.intents.guilds is True
    assert client.intents.guild_messages is True
    assert client.intents.dm_messages is True
    assert client.intents.message_content is False
    assert client.http.proxy == "http://127.0.0.1:7897"
    assert client.allowed_mentions is not None
    assert client.allowed_mentions.everyone is False
