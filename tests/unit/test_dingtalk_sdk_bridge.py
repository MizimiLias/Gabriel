"""SDK bridge tests against the real dingtalk_stream package.

These pin the two contracts the SDK actually relies on: it calls
``raw_process`` on a registered callback handler, and ``CallbackMessage.data``
is a plain dict that must be converted into a ``ChatbotMessage``.
"""

import json
from typing import Any

import pytest

pytest.importorskip("dingtalk_stream")

from dingtalk_stream.frames import CallbackMessage
from dingtalk_stream.handlers import CallbackHandler

from app.integrations.dingtalk.sdk import build_sdk_callback_handler


class RecordingPipeline:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    async def handle_chatbot_message(self, message: Any, *, chatbot: Any) -> None:
        self.messages.append(message)


class RecordingChatbot:
    def reply_text(self, text: str, incoming_message: Any) -> Any:
        return None


def _callback_message() -> CallbackMessage:
    payload = {
        "msgId": "msg-1",
        "conversationType": "1",
        "conversationId": "cid-1",
        "senderId": "sender-1",
        "senderStaffId": "staff-1",
        "senderNick": "Alice",
        "msgtype": "text",
        "messageType": "text",
        "text": {"content": "hello"},
        "sessionWebhook": "https://example.invalid/hook",
    }
    return CallbackMessage.from_dict(
        {
            "specVersion": "1.0",
            "type": "CALLBACK",
            "headers": {"messageId": "callback-1", "topic": "/v1.0/im/bot/messages/get"},
            "data": json.dumps(payload),
        }
    )


def test_bridge_is_an_sdk_callback_handler() -> None:
    """The SDK calls ``raw_process``; only a CallbackHandler subclass provides it."""

    pipeline = RecordingPipeline()
    handler = build_sdk_callback_handler(
        pipeline, chatbot=RecordingChatbot(), client=object()
    )

    assert isinstance(handler, CallbackHandler)
    assert callable(getattr(handler, "raw_process", None))


async def test_bridge_converts_the_callback_payload_into_a_chatbot_message() -> None:
    pipeline = RecordingPipeline()
    handler = build_sdk_callback_handler(
        pipeline, chatbot=RecordingChatbot(), client=object()
    )

    await handler.process(_callback_message())
    await handler.drain()

    assert len(pipeline.messages) == 1
    message = pipeline.messages[0]
    # Attribute access is what to_channel_message relies on.
    assert message.message_id == "msg-1"
    assert message.conversation_type == "1"
    assert message.text.content == "hello"
    assert message.session_webhook == "https://example.invalid/hook"


async def test_bridge_acks_with_the_sdk_ack_envelope() -> None:
    pipeline = RecordingPipeline()
    handler = build_sdk_callback_handler(
        pipeline, chatbot=RecordingChatbot(), client=object()
    )

    ack = await handler.raw_process(_callback_message())

    assert ack.code == 200
    assert ack.headers.message_id == "callback-1"
    await handler.drain()
