"""DingTalk Stream transport connector.

The SDK owns reconnection, so this connector only bridges its callback handler into
the channel pipeline. Callbacks are acknowledged immediately and processed in a
background task: DingTalk redelivers a message whose ack is late, and the shared
``inbound_events`` claim already makes redelivery safe.
"""

import asyncio
from collections.abc import Callable
from typing import Any, Protocol

import structlog

logger = structlog.get_logger(__name__)

_STREAM_TOPIC = "/v1.0/im/bot/messages/get"
_ACK_OK = 200
_MAX_CONCURRENT_MESSAGES = 16
_DRAIN_TIMEOUT_SECONDS = 30.0


class StreamClient(Protocol):
    """The SDK client surface this connector uses."""

    websocket: Any

    def register_callback_handler(self, topic: str, handler: Any) -> None: ...

    async def start(self) -> None: ...

    async def close(self) -> None: ...


class ChatbotPipeline(Protocol):
    """The handler method the SDK callback funnels into."""

    async def handle_chatbot_message(self, message: Any, *, chatbot: Any) -> None: ...


class AckThenProcessHandler:
    """SDK callback handler that acks immediately and works in the background.

    It deliberately does not subclass the SDK's ``ChatbotHandler`` so the connector
    stays importable (and testable) without a live SDK connection.
    """

    def __init__(self, *, chatbot: Any, chatbot_handler: ChatbotPipeline) -> None:
        self._chatbot = chatbot
        self._chatbot_handler = chatbot_handler
        self._tasks: set[asyncio.Task[None]] = set()
        self._semaphore = asyncio.Semaphore(_MAX_CONCURRENT_MESSAGES)

    async def process(self, message: Any) -> tuple[int, str]:
        """Acknowledge one callback and schedule the slow work."""

        task = asyncio.create_task(self._run(message))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return _ACK_OK, "ok"

    async def _run(self, payload: Any) -> None:
        try:
            async with self._semaphore:
                await self._chatbot_handler.handle_chatbot_message(payload, chatbot=self._chatbot)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(
                "dingtalk_message_failed",
                error_type=type(exc).__name__,
            )

    async def drain(self) -> None:
        """Wait for every in-flight message task (used on shutdown and in tests)."""

        if not self._tasks:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*list(self._tasks), return_exceptions=True),
                timeout=_DRAIN_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning("dingtalk_drain_timed_out", pending=len(self._tasks))


class DingTalkStreamConnector:
    """Own one DingTalk Stream connection."""

    name = "dingtalk"

    def __init__(
        self,
        *,
        handler_factory: Callable[[StreamClient], AckThenProcessHandler],
        client_factory: Callable[[], StreamClient],
        topic: str = _STREAM_TOPIC,
    ) -> None:
        self._handler_factory = handler_factory
        self._client_factory = client_factory
        self._topic = topic
        self._client: StreamClient | None = None
        self._handler: AckThenProcessHandler | None = None

    async def run(self) -> None:
        """Open the Stream connection and wait for it to terminate."""

        client = self._client_factory()
        # The SDK chatbot object is the handler's reply function, so the handler is
        # built only after the client exists.
        handler = self._handler_factory(client)
        client.register_callback_handler(self._topic, handler)
        self._handler = handler
        self._client = client
        try:
            await client.start()
        finally:
            await self.close()

    async def close(self) -> None:
        """Drain in-flight messages and close the SDK connection."""

        if self._handler is not None:
            await self._handler.drain()
            self._handler = None
        client = self._client
        if client is None:
            return
        self._client = None
        try:
            await client.close()
        except Exception as exc:
            logger.warning(
                "dingtalk_close_failed",
                error_type=type(exc).__name__,
            )


__all__ = [
    "AckThenProcessHandler",
    "DingTalkStreamConnector",
    "StreamClient",
]
