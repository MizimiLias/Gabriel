"""Discord message routing, identity, and reply formatting tests."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from app.domain.content import parse_stored_parts, plain_text_from_parts
from app.domain.session import SessionSource
from app.integrations.channel import ChannelInboundMessage
from app.integrations.discord.handler import DiscordMessageHandler, resolve_discord_session
from app.services.chat_service import ChatService
from tests.support import (
    CHANNEL_TURN_OPTIONS,
    FakeChatModel,
    FakeChatRepository,
    make_settings,
    reminder_text_from_parts,
)


@dataclass
class FakeEventStore:
    claimed: set[tuple[SessionSource, str]] = field(default_factory=set)
    statuses: dict[tuple[SessionSource, str], str] = field(default_factory=dict)
    errors: dict[tuple[SessionSource, str], str] = field(default_factory=dict)

    async def claim(self, source: SessionSource, external_event_id: str) -> bool:
        key = (source, external_event_id)
        if key in self.claimed:
            return False
        self.claimed.add(key)
        return True

    async def mark_completed(self, source: SessionSource, external_event_id: str) -> None:
        self.statuses[(source, external_event_id)] = "completed"

    async def mark_failed(
        self, source: SessionSource, external_event_id: str, error_type: str
    ) -> None:
        key = (source, external_event_id)
        self.statuses[key] = "failed"
        self.errors[key] = error_type


def _inbound_message(
    *,
    source: SessionSource,
    event_id: str,
    conversation_id: str,
    content: str,
    replies: list[tuple[str, int]],
    image_urls: tuple[str, ...] = (),
    sender_name: str | None = None,
    sender_id: str | None = None,
) -> ChannelInboundMessage:
    async def reply(text: str, sequence: int) -> object:
        replies.append((text, sequence))
        return object()

    return ChannelInboundMessage(
        source=source,
        event_id=event_id,
        conversation_id=conversation_id,
        text_parts=(content,),
        image_urls=image_urls,
        reply=reply,
        sender_name=sender_name,
        sender_id=sender_id,
    )


def _handler(
    repository: FakeChatRepository,
    model: FakeChatModel,
    store: FakeEventStore,
) -> DiscordMessageHandler:
    service = ChatService(
        repository=repository,  # type: ignore[arg-type]
        model=model.as_base_chat_model(),
        settings=make_settings(),
    )

    @asynccontextmanager
    async def service_scope() -> AsyncIterator[ChatService]:
        yield service

    @asynccontextmanager
    async def store_scope() -> AsyncIterator[FakeEventStore]:
        yield store

    return DiscordMessageHandler(
        app_timezone="Asia/Shanghai",
        service_scope=service_scope,
        event_store_scope=store_scope,
        turn_options=CHANNEL_TURN_OPTIONS,
    )


def test_session_identity_is_stable_per_discord_conversation() -> None:
    first = resolve_discord_session(SessionSource.DISCORD_C2C, "dm-1")
    repeated = resolve_discord_session(SessionSource.DISCORD_C2C, "dm-1")
    other_channel = resolve_discord_session(SessionSource.DISCORD_C2C, "dm-2")
    guild = resolve_discord_session(SessionSource.DISCORD_GROUP, "dm-1")

    assert first == repeated
    assert first.session_id != other_channel.session_id
    assert first.session_id != guild.session_id
    assert first.external_key == "discord:dm-1"


async def test_dm_and_guild_messages_keep_separate_sessions() -> None:
    repository = FakeChatRepository()
    replies: list[tuple[str, int]] = []
    handler = _handler(repository, FakeChatModel(response="answer"), FakeEventStore())

    for source, event_id, conversation_id in (
        (SessionSource.DISCORD_C2C, "event-1", "dm-1"),
        (SessionSource.DISCORD_GROUP, "event-2", "channel-1"),
    ):
        await handler.handle(
            _inbound_message(
                source=source,
                event_id=event_id,
                conversation_id=conversation_id,
                content="hello",
                replies=replies,
            )
        )

    assert len(repository.messages) == 2
    assert set(repository.sources.values()) == {
        SessionSource.DISCORD_C2C,
        SessionSource.DISCORD_GROUP,
    }
    assert set(repository.external_keys.values()) == {"discord:dm-1", "discord:channel-1"}


async def test_guild_message_puts_sender_in_reminder() -> None:
    repository = FakeChatRepository()
    replies: list[tuple[str, int]] = []
    handler = _handler(repository, FakeChatModel(response="answer"), FakeEventStore())

    await handler.handle(
        _inbound_message(
            source=SessionSource.DISCORD_GROUP,
            event_id="event-1",
            conversation_id="channel-1",
            content="hello",
            replies=replies,
            sender_name="Alice",
            sender_id="123456789",
        )
    )

    stored_parts = repository.saved_exchanges[0][1]
    assert plain_text_from_parts(parse_stored_parts(stored_parts)) == "hello"
    reminder = reminder_text_from_parts(stored_parts)
    assert "Sender: Alice (id: 123456789)" in reminder


async def test_dm_message_has_no_sender_line() -> None:
    repository = FakeChatRepository()
    replies: list[tuple[str, int]] = []
    handler = _handler(repository, FakeChatModel(response="answer"), FakeEventStore())

    await handler.handle(
        _inbound_message(
            source=SessionSource.DISCORD_C2C,
            event_id="event-1",
            conversation_id="dm-1",
            content="hello",
            replies=replies,
            sender_name="Alice",
            sender_id="123456789",
        )
    )

    stored_parts = repository.saved_exchanges[0][1]
    assert "Sender:" not in reminder_text_from_parts(stored_parts)


async def test_duplicate_event_is_processed_once() -> None:
    repository = FakeChatRepository()
    store = FakeEventStore()
    replies: list[tuple[str, int]] = []
    handler = _handler(repository, FakeChatModel(response="answer"), store)
    message = _inbound_message(
        source=SessionSource.DISCORD_C2C,
        event_id="event-1",
        conversation_id="dm-1",
        content="hello",
        replies=replies,
    )

    await handler.handle(message)
    await handler.handle(message)

    assert len(repository.saved_exchanges) == 1
    assert replies == [("answer", 1)]
    assert store.statuses[(SessionSource.DISCORD_C2C, "event-1")] == "completed"


async def test_image_only_message_is_processed() -> None:
    repository = FakeChatRepository()
    replies: list[tuple[str, int]] = []
    handler = _handler(repository, FakeChatModel(response="answer"), FakeEventStore())

    await handler.handle(
        _inbound_message(
            source=SessionSource.DISCORD_C2C,
            event_id="event-1",
            conversation_id="dm-1",
            content="",
            image_urls=("https://cdn.discordapp.com/image.png",),
            replies=replies,
        )
    )

    assert repository.saved_exchanges[0][1][0]["type"] == "image_url"
    assert replies == [("answer", 1)]


async def test_long_dm_reply_is_split_into_four_parts() -> None:
    repository = FakeChatRepository()
    replies: list[tuple[str, int]] = []
    handler = _handler(repository, FakeChatModel(response="x" * 9_000), FakeEventStore())

    await handler.handle(
        _inbound_message(
            source=SessionSource.DISCORD_C2C,
            event_id="event-1",
            conversation_id="dm-1",
            content="hello",
            replies=replies,
        )
    )

    assert len(replies) == 4
    assert [sequence for _, sequence in replies] == [1, 2, 3, 4]
    assert all(len(content) <= 1_900 for content, _ in replies)
    assert replies[-1][0].endswith("已截断）")  # noqa: RUF001


async def test_long_guild_reply_is_split_into_five_parts() -> None:
    repository = FakeChatRepository()
    replies: list[tuple[str, int]] = []
    handler = _handler(repository, FakeChatModel(response="x" * 12_000), FakeEventStore())

    await handler.handle(
        _inbound_message(
            source=SessionSource.DISCORD_GROUP,
            event_id="event-1",
            conversation_id="channel-1",
            content="hello",
            replies=replies,
        )
    )

    assert len(replies) == 5
    assert [sequence for _, sequence in replies] == [1, 2, 3, 4, 5]
    assert all(len(content) <= 1_900 for content, _ in replies)
    assert replies[-1][0].endswith("已截断）")  # noqa: RUF001
