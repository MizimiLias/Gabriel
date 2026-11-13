"""Concrete DingTalk Stream SDK wiring.

This is the only module that imports ``dingtalk_stream``. The connector and message
handler stay SDK-shape-only so they are unit testable without the dependency.

Two SDK contracts are honoured here:

* The Stream client calls ``raw_process`` on a registered callback handler and only
  ``CallbackHandler`` provides it, so the bridge must subclass it.
* ``CallbackMessage.data`` is a plain dict; it must be parsed with
  ``ChatbotMessage.from_dict`` before the attribute-based mapping can read it.
"""

from typing import Any, cast

from app.integrations.dingtalk.connector import (
    AckThenProcessHandler,
    DingTalkStreamConnector,
    StreamClient,
)
from app.integrations.dingtalk.handler import DingTalkMessageHandler

_TOPIC = "/v1.0/im/bot/messages/get"


class SdkChatbot:
    """Adapt the official ``ChatbotHandler`` to the connector's reply hook."""

    def __init__(self, client: Any) -> None:
        from dingtalk_stream.chatbot import ChatbotHandler

        self._handler = ChatbotHandler()
        self._handler.dingtalk_client = client

    def reply_text(self, text: str, incoming_message: Any) -> Any:
        """Send one text reply through the message's session webhook (blocking)."""

        return self._handler.reply_text(text, incoming_message)


def build_sdk_client(client_id: str, client_secret: str) -> Any:
    """Construct the official Stream client."""

    from dingtalk_stream import Credential, DingTalkStreamClient

    return DingTalkStreamClient(Credential(client_id, client_secret))


def build_sdk_callback_handler(
    pipeline: DingTalkMessageHandler,
    *,
    chatbot: Any,
    client: Any,
) -> Any:
    """Build the SDK callback handler that acks fast and processes in the background."""

    from dingtalk_stream.chatbot import ChatbotMessage
    from dingtalk_stream.handlers import CallbackHandler

    ack_runner = AckThenProcessHandler(chatbot=chatbot, chatbot_handler=pipeline)

    class BridgeCallbackHandler(CallbackHandler):  # type: ignore[misc]
        """SDK callback handler: ack immediately, then convert and dispatch."""

        def __init__(self) -> None:
            super().__init__()
            self.dingtalk_client = client

        async def process(self, message: Any) -> tuple[int, str]:
            # ``message`` is a CallbackMessage whose ``data`` is the raw payload dict.
            parsed = ChatbotMessage.from_dict(message.data)
            return await ack_runner.process(parsed)

        async def drain(self) -> None:
            await ack_runner.drain()

    return BridgeCallbackHandler()


def build_dingtalk_connector(
    message_handler: DingTalkMessageHandler,
    *,
    client_id: str,
    client_secret: str,
) -> DingTalkStreamConnector:
    """Assemble the connector around the official SDK client."""

    def client_factory() -> StreamClient:
        return cast(StreamClient, build_sdk_client(client_id, client_secret))

    def handler_factory(client: StreamClient) -> Any:
        return build_sdk_callback_handler(
            message_handler,
            chatbot=SdkChatbot(client),
            client=client,
        )

    return DingTalkStreamConnector(
        handler_factory=handler_factory,
        client_factory=client_factory,
        topic=_TOPIC,
    )


__all__ = [
    "build_dingtalk_connector",
    "build_sdk_callback_handler",
    "build_sdk_client",
]
