"""DingTalk Stream connector tests with a fake SDK client."""

import asyncio
from typing import Any

from app.integrations.dingtalk.connector import (
    AckThenProcessHandler,
    DingTalkStreamConnector,
)


class FakeSdkClient:
    """Stand-in for dingtalk_stream.DingTalkStreamClient."""

    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}
        self.started = False
        self.closed = False
        self.websocket = None

    def register_callback_handler(self, topic: str, handler: Any) -> None:
        self.handlers[topic] = handler

    async def start(self) -> None:
        self.started = True
        await asyncio.sleep(3600)

    async def close(self) -> None:
        self.closed = True


class FakeChatbotHandler:
    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.gate = asyncio.Event()

    async def handle_chatbot_message(self, message: Any, *, chatbot: Any) -> None:
        self.calls.append(message)
        await self.gate.wait()


class FakeSdkMessage:
    def __init__(self, payload: object = None) -> None:
        self.data = payload


def _ack_handler(pipeline: FakeChatbotHandler) -> AckThenProcessHandler:
    return AckThenProcessHandler(chatbot=object(), chatbot_handler=pipeline)


async def test_ack_is_returned_before_processing_finishes() -> None:
    pipeline = FakeChatbotHandler()
    handler = _ack_handler(pipeline)

    code, _message = await handler.process(FakeSdkMessage("payload"))

    assert code == 200
    await asyncio.sleep(0)
    assert pipeline.calls == ["payload"]


async def test_drain_waits_for_background_processing() -> None:
    pipeline = FakeChatbotHandler()
    handler = _ack_handler(pipeline)

    await handler.process(FakeSdkMessage("payload"))
    pipeline.gate.set()
    await handler.drain()

    assert pipeline.calls == ["payload"]


async def test_connector_registers_the_chatbot_topic_and_starts_the_sdk() -> None:
    sdk_client = FakeSdkClient()
    handler = _ack_handler(FakeChatbotHandler())
    connector = DingTalkStreamConnector(
        handler_factory=lambda _client: handler,
        client_factory=lambda: sdk_client,
        topic="/v1.0/im/bot/messages/get",
    )

    run_task = asyncio.create_task(connector.run())
    await asyncio.sleep(0)

    assert sdk_client.started is True
    assert sdk_client.handlers["/v1.0/im/bot/messages/get"] is handler

    await connector.close()
    run_task.cancel()
    await asyncio.gather(run_task, return_exceptions=True)
    assert sdk_client.closed is True


async def test_connector_close_is_idempotent_and_tolerates_sdk_errors() -> None:
    class ExplodingClient(FakeSdkClient):
        async def close(self) -> None:
            raise RuntimeError("already closed")

    sdk_client = ExplodingClient()
    handler = _ack_handler(FakeChatbotHandler())
    connector = DingTalkStreamConnector(
        handler_factory=lambda _client: handler,
        client_factory=lambda: sdk_client,
        topic="/v1.0/im/bot/messages/get",
    )

    run_task = asyncio.create_task(connector.run())
    await asyncio.sleep(0)
    await connector.close()
    await connector.close()
    run_task.cancel()
    await asyncio.gather(run_task, return_exceptions=True)
