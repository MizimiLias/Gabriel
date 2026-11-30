"""DingTalk Stream adapter tests using a fake SDK message."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

from app.domain.session import SessionSource
from app.integrations.channel import ChannelInboundMessage
from app.integrations.dingtalk.handler import (
    DingTalkMessageHandler,
    to_channel_message,
)
from app.services.chat_service import ChatService
from tests.support import (
    CHANNEL_TURN_OPTIONS,
    FakeChatModel,
    FakeChatRepository,
    make_settings,
    reminder_text_from_parts,
)


class FakeText:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeRichText:
    def __init__(self, rich_text_list: list[dict[str, str]]) -> None:
        self.rich_text_list = rich_text_list


class FakeChatbotMessage:
    """Mirrors the subset of dingtalk_stream.chatbot.ChatbotMessage we consume."""

    def __init__(
        self,
        *,
        message_id: str = "msg-1",
        conversation_type: str = "1",
        conversation_id: str = "cid-1",
        sender_id: str = "sender-open-id",
        sender_staff_id: str = "staff-1",
        sender_nick: str = "Alice",
        message_type: str = "text",
        text: str | None = "hello",
        rich_text_list: list[dict[str, str]] | None = None,
        session_webhook: str = "https://example.invalid/hook",
    ) -> None:
        self.message_id = message_id
        self.conversation_type = conversation_type
        self.conversation_id = conversation_id
        self.sender_id = sender_id
        self.sender_staff_id = sender_staff_id
        self.sender_nick = sender_nick
        self.message_type = message_type
        self.text = FakeText(text) if text is not None else None
        self.rich_text_content = (
            FakeRichText(rich_text_list) if rich_text_list is not None else None
        )
        self.image_content = None
        self.session_webhook = session_webhook


def _handler() -> DingTalkMessageHandler:
    repository = FakeChatRepository()
    model = FakeChatModel(response="answer")
    service = ChatService(
        repository=repository,  # type: ignore[arg-type]
        model=model.as_base_chat_model(),
        settings=make_settings(),
    )

    @asynccontextmanager
    async def service_scope() -> AsyncIterator[ChatService]:
        yield service

    @asynccontextmanager
    async def store_scope() -> AsyncIterator[object]:
        class _Store:
            async def claim(self, source: SessionSource, event_id: str) -> bool:
                return True

            async def mark_completed(self, source: SessionSource, event_id: str) -> None:
                return None

            async def mark_failed(
                self, source: SessionSource, event_id: str, error_type: str
            ) -> None:
                return None

        yield _Store()

    return DingTalkMessageHandler(
        app_timezone="Asia/Shanghai",
        service_scope=service_scope,
        event_store_scope=store_scope,
        turn_options=CHANNEL_TURN_OPTIONS,
    )


def test_direct_message_maps_to_a_c2c_session() -> None:
    message = FakeChatbotMessage(conversation_type="1")

    channel_message = to_channel_message(message, reply=lambda text, sequence: None)

    assert channel_message.source is SessionSource.DINGTALK_C2C
    assert channel_message.conversation_id == "staff-1"
    assert channel_message.event_id == "msg-1"
    assert channel_message.text_parts == ("hello",)


def test_group_message_maps_to_a_group_session() -> None:
    message = FakeChatbotMessage(conversation_type="2", conversation_id="cid-group")

    channel_message = to_channel_message(message, reply=lambda text, sequence: None)

    assert channel_message.source is SessionSource.DINGTALK_GROUP
    assert channel_message.conversation_id == "cid-group"


def test_c2c_falls_back_to_sender_id_without_a_staff_id() -> None:
    message = FakeChatbotMessage(conversation_type="1", sender_staff_id=None)

    channel_message = to_channel_message(message, reply=lambda text, sequence: None)

    assert channel_message.conversation_id == "sender-open-id"


def test_mention_prefix_is_stripped_from_the_text() -> None:
    message = FakeChatbotMessage(text="@Gabriel  hello there")

    channel_message = to_channel_message(
        message, reply=lambda text, sequence: None, mention_name="Gabriel"
    )

    assert channel_message.text_parts == ("hello there",)


def test_image_message_yields_no_text_parts() -> None:
    message = FakeChatbotMessage(message_type="picture", text=None)

    channel_message = to_channel_message(message, reply=lambda text, sequence: None)

    assert channel_message.text_parts == ()
    assert channel_message.image_urls == ()


def test_rich_text_is_flattened_into_one_text_part() -> None:
    message = FakeChatbotMessage(
        message_type="richText",
        text=None,
        rich_text_list=[{"text": "first line"}, {"text": "second line"}],
    )

    channel_message = to_channel_message(message, reply=lambda text, sequence: None)

    assert channel_message.text_parts == ("first line\nsecond line",)


async def test_handler_creates_one_dingtalk_session_per_conversation() -> None:
    handler = _handler()
    message = FakeChatbotMessage(conversation_type="2", conversation_id="cid-group")
    replies: list[tuple[str, int]] = []

    async def reply(text: str, sequence: int) -> object:
        replies.append((text, sequence))
        return None

    channel_message = to_channel_message(message, reply=reply)
    await handler.handle(channel_message)

    assert replies == [("answer", 1)]


async def test_handler_replies_with_the_unsupported_notice_for_images() -> None:
    handler = _handler()
    message = FakeChatbotMessage(message_type="picture", text=None)
    replies: list[tuple[str, int]] = []

    async def reply(text: str, sequence: int) -> object:
        replies.append((text, sequence))
        return None

    await handler.handle(to_channel_message(message, reply=reply))

    assert replies == [(handler.unsupported_message, 1)]


async def test_long_reply_is_sent_whole_not_split_at_the_qq_limit() -> None:
    """DingTalk does not share QQ's 1500-character per-message cap."""

    repository = FakeChatRepository()
    model = FakeChatModel(response="x" * 9_000)
    service = ChatService(
        repository=repository,  # type: ignore[arg-type]
        model=model.as_base_chat_model(),
        settings=make_settings(),
    )

    @asynccontextmanager
    async def service_scope() -> AsyncIterator[ChatService]:
        yield service

    class _Store:
        async def claim(self, source: SessionSource, event_id: str) -> bool:
            return True

        async def mark_completed(self, source: SessionSource, event_id: str) -> None:
            return None

        async def mark_failed(self, source: SessionSource, event_id: str, error_type: str) -> None:
            return None

    @asynccontextmanager
    async def store_scope() -> AsyncIterator[_Store]:
        yield _Store()

    handler = DingTalkMessageHandler(
        app_timezone="Asia/Shanghai",
        service_scope=service_scope,
        event_store_scope=store_scope,
        turn_options=CHANNEL_TURN_OPTIONS,
    )
    replies: list[tuple[str, int]] = []

    async def reply(text: str, sequence: int) -> object:
        replies.append((text, sequence))
        return None

    await handler.handle(to_channel_message(FakeChatbotMessage(), reply=reply))

    assert [sequence for _text, sequence in replies] == [1]
    assert len(replies[0][0]) == 9_000


async def test_group_sender_line_is_added_to_the_reminder() -> None:
    captured: dict[str, object] = {}

    class RecordingService:
        async def send_message(
            self, _session_id: object, contents: object, **_kwargs: object
        ) -> object:
            captured["contents"] = contents
            return SimpleNamespace(
                message=SimpleNamespace(contents=[{"type": "text", "text": "answer"}])
            )

    @asynccontextmanager
    async def service_scope() -> AsyncIterator[RecordingService]:
        yield RecordingService()

    class _Store:
        async def claim(self, source: SessionSource, event_id: str) -> bool:
            return True

        async def mark_completed(self, source: SessionSource, event_id: str) -> None:
            return None

        async def mark_failed(self, source: SessionSource, event_id: str, error_type: str) -> None:
            return None

    @asynccontextmanager
    async def store_scope() -> AsyncIterator[_Store]:
        yield _Store()

    handler = DingTalkMessageHandler(
        app_timezone="Asia/Shanghai",
        service_scope=service_scope,  # type: ignore[arg-type]
        event_store_scope=store_scope,
        turn_options=CHANNEL_TURN_OPTIONS,
    )
    replies: list[tuple[str, int]] = []

    async def reply(text: str, sequence: int) -> object:
        replies.append((text, sequence))
        return None

    await handler.handle(
        to_channel_message(
            FakeChatbotMessage(
                conversation_type="2",
                conversation_id="cid-group",
                sender_nick="Alice",
                sender_id="sender-1",
            ),
            reply=reply,
        )
    )

    contents = captured["contents"]
    assert isinstance(contents, list)
    assert "Sender: Alice (id: sender-1)" in reminder_text_from_parts(contents)


async def test_handler_identity_is_stable_and_source_scoped() -> None:
    handler = _handler()
    direct = to_channel_message(
        FakeChatbotMessage(conversation_type="1"), reply=lambda text, sequence: None
    )
    group = to_channel_message(
        FakeChatbotMessage(conversation_type="2", conversation_id="cid-1"),
        reply=lambda text, sequence: None,
    )

    assert await handler._resolve_identity(direct) != await handler._resolve_identity(group)
    assert isinstance(direct, ChannelInboundMessage)
