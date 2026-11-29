"""Channel-neutral inbound message handling tests."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import ClassVar
from uuid import NAMESPACE_URL, UUID, uuid5

from app.entities.chat_session import SessionSource
from app.integrations.channel import (
    ChannelInboundMessage,
    ChatChannelHandler,
    SessionIdentity,
    format_sender_line,
    resolve_session_id,
)
from app.prompts import TITLE_SYSTEM_PROMPT
from app.services.chat_service import ChatService
from tests.support import FakeChatModel, FakeChatRepository, make_settings


class FakeEventStore:
    def __init__(self) -> None:
        self.claimed: set[tuple[SessionSource, str]] = set()
        self.completed: list[tuple[SessionSource, str]] = []
        self.failed: list[tuple[SessionSource, str, str]] = []

    async def claim(self, source: SessionSource, external_event_id: str) -> bool:
        key = (source, external_event_id)
        if key in self.claimed:
            return False
        self.claimed.add(key)
        return True

    async def mark_completed(self, source: SessionSource, external_event_id: str) -> None:
        self.completed.append((source, external_event_id))

    async def mark_failed(
        self, source: SessionSource, external_event_id: str, error_type: str
    ) -> None:
        self.failed.append((source, external_event_id, error_type))


class _StubChannelHandler(ChatChannelHandler):
    """Minimal second channel used to prove the base handler is channel-neutral."""

    channel_name = "test"
    reply_limits: ClassVar[dict[SessionSource, int]] = {SessionSource.WEB: 2}

    async def _resolve_identity(self, message: ChannelInboundMessage) -> SessionIdentity:
        external_key = f"test:{message.conversation_id}"
        return SessionIdentity(
            session_id=resolve_session_id(message.source, external_key),
            external_key=external_key,
        )


def _message(
    *,
    text: str = "hello",
    event_id: str = "event-1",
    conversation_id: str = "room-1",
    source: SessionSource = SessionSource.WEB,
    replies: list[tuple[str, int]] | None = None,
) -> ChannelInboundMessage:
    recorded = replies if replies is not None else []

    async def reply(content: str, sequence: int) -> object:
        recorded.append((content, sequence))
        return None

    return ChannelInboundMessage(
        source=source,
        event_id=event_id,
        conversation_id=conversation_id,
        text_parts=(text,),
        image_urls=(),
        reply=reply,
    )


def _handler(
    *,
    store: FakeEventStore | None = None,
    model: FakeChatModel | None = None,
) -> tuple[_StubChannelHandler, FakeEventStore, FakeChatRepository, FakeChatModel]:
    repository = FakeChatRepository()
    chat_model = model or FakeChatModel(response="answer")
    event_store = store or FakeEventStore()
    service = ChatService(
        repository=repository,  # type: ignore[arg-type]
        model=chat_model.as_base_chat_model(),
        settings=make_settings(),
    )

    @asynccontextmanager
    async def service_scope() -> AsyncIterator[ChatService]:
        yield service

    @asynccontextmanager
    async def event_store_scope() -> AsyncIterator[FakeEventStore]:
        yield event_store

    handler = _StubChannelHandler(
        app_timezone="Asia/Shanghai",
        service_scope=service_scope,
        event_store_scope=event_store_scope,
    )
    return handler, event_store, repository, chat_model


def test_resolve_session_id_is_deterministic_per_source() -> None:
    first = resolve_session_id(SessionSource.WEB, "room-1")
    repeated = resolve_session_id(SessionSource.WEB, "room-1")
    other_source = resolve_session_id(SessionSource.QQ_C2C, "room-1")

    assert isinstance(first, UUID)
    assert first == repeated
    assert first != other_source


def test_resolve_session_id_uses_the_documented_formula() -> None:
    expected = uuid5(NAMESPACE_URL, "gabriel:qq_c2c:app-1:user-1")

    assert resolve_session_id(SessionSource.QQ_C2C, "app-1:user-1") == expected


async def test_handler_persists_one_turn_and_marks_the_event_completed() -> None:
    handler, store, repository, _model = _handler()

    await handler.handle(_message(text="hello"))

    assert store.completed == [(SessionSource.WEB, "event-1")]
    assert store.failed == []
    sessions = list(repository.messages)
    assert len(sessions) == 1
    assert [row.role for row in repository.messages[sessions[0]]] == ["user", "assistant"]


async def test_handler_ignores_a_duplicate_event() -> None:
    handler, store, repository, model = _handler()
    message = _message(event_id="event-1")

    await handler.handle(message)
    await handler.handle(message)

    chat_calls = [call for call in model.calls if call[0].text != TITLE_SYSTEM_PROMPT]
    assert len(chat_calls) == 1
    assert [row.role for row in repository.messages[next(iter(repository.messages))]] == [
        "user",
        "assistant",
    ]
    assert store.completed == [(SessionSource.WEB, "event-1")]


async def test_handler_replies_with_the_unsupported_notice_for_empty_input() -> None:
    handler, store, repository, model = _handler()
    replies: list[tuple[str, int]] = []

    await handler.handle(_message(text="   ", replies=replies))

    assert replies == [(handler.unsupported_message, 1)]
    assert repository.messages == {}
    assert model.calls == []
    assert store.completed == [(SessionSource.WEB, "event-1")]


async def test_handler_marks_the_event_failed_when_the_model_fails() -> None:
    handler, store, repository, _model = _handler(model=FakeChatModel(fail=True))
    replies: list[tuple[str, int]] = []

    await handler.handle(_message(replies=replies))

    assert replies == [(handler.upstream_error_message, 1)]
    assert store.failed and store.failed[0][0] == SessionSource.WEB
    assert store.completed == []
    assert repository.messages == {}


async def test_handler_splits_a_long_reply_into_the_channel_limit() -> None:
    handler, _store, _repository, _model = _handler(model=FakeChatModel(response="x" * 9_000))
    replies: list[tuple[str, int]] = []

    await handler.handle(_message(replies=replies))

    assert len(replies) == 2
    assert [sequence for _text, sequence in replies] == [1, 2]


def _sender_message(*, sender_name: str | None, sender_id: str | None) -> ChannelInboundMessage:
    async def reply(_content: str, _sequence: int) -> object:
        return None

    return ChannelInboundMessage(
        source=SessionSource.QQ_GROUP,
        event_id="event-1",
        conversation_id="room-1",
        text_parts=("hello",),
        image_urls=(),
        reply=reply,
        sender_name=sender_name,
        sender_id=sender_id,
    )


def test_format_sender_line_renders_name_and_id() -> None:
    line = format_sender_line(
        _sender_message(sender_name="Alice", sender_id="member-1"), id_label="openid"
    )

    assert line == "Sender: Alice (openid: member-1)"


def test_format_sender_line_renders_name_only() -> None:
    line = format_sender_line(_sender_message(sender_name="Alice", sender_id=None))

    assert line == "Sender: Alice"


def test_format_sender_line_renders_id_only() -> None:
    line = format_sender_line(
        _sender_message(sender_name=None, sender_id="member-1"), id_label="openid"
    )

    assert line == "Sender: openid member-1"


def test_format_sender_line_returns_none_without_identity() -> None:
    assert format_sender_line(_sender_message(sender_name=None, sender_id=None)) is None


def test_format_sender_line_sanitizes_and_truncates_by_default() -> None:
    line = format_sender_line(
        _sender_message(sender_name="  <Alice>\n\tAdmin  ", sender_id="b" * 200),
        id_label="openid",
    )

    assert line == f"Sender: Alice Admin (openid: {'b' * 127}…)"


def test_format_sender_line_can_preserve_raw_values() -> None:
    line = format_sender_line(
        _sender_message(sender_name="<Alice>", sender_id="member-1"),
        sanitize=False,
    )

    assert line == "Sender: <Alice> (id: member-1)"
