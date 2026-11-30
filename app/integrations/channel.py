"""Channel-neutral inbound message plumbing shared by every integration.

An adapter owns transport and the platform payload. Everything below — idempotency
claiming, content assembly, the runtime reminder, the single chat-service call, reply
splitting, and status bookkeeping — is identical for every channel, so it lives here.
"""

from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import ClassVar, Protocol
from uuid import NAMESPACE_URL, UUID, uuid5

import structlog

from app.domain.content import (
    ContentPart,
    ImageURL,
    ImageURLPart,
    TextPart,
    parse_stored_parts,
    plain_text_from_parts,
    validate_user_contents,
)
from app.domain.session import SessionSource
from app.domain.turn import SessionBinding, TurnOptions
from app.exceptions.chat import ChatUpstreamError
from app.reminders import append_runtime_reminder, sanitize_reminder_field
from app.services.chat_service import ChatService

logger = structlog.get_logger(__name__)

_UNSUPPORTED_MESSAGE = "目前仅支持文本和图片消息。"
_OVERSIZED_INPUT_MESSAGE = "消息过长，请缩短后再试。"  # noqa: RUF001
_UPSTREAM_ERROR_MESSAGE = "Gabriel 暂时无法回复，请稍后再试。"  # noqa: RUF001

_MAX_REPLY_CHARS = 1_500
_TRUNCATED_SUFFIX = "\n\n…（内容过长，已截断）"  # noqa: RUF001


class InboundEventStore(Protocol):
    """Idempotency operations required by a channel handler."""

    async def claim(self, source: SessionSource, external_event_id: str) -> bool: ...

    async def mark_completed(self, source: SessionSource, external_event_id: str) -> None: ...

    async def mark_failed(
        self, source: SessionSource, external_event_id: str, error_type: str
    ) -> None: ...


type ServiceScope = Callable[[], AbstractAsyncContextManager[ChatService]]
type EventStoreScope = Callable[[], AbstractAsyncContextManager[InboundEventStore]]
type ReplyFunction = Callable[[str, int], Awaitable[object]]


def resolve_session_id(source: SessionSource, external_key: str) -> UUID:
    """Derive the stable session UUID for one conversation on one channel."""

    return uuid5(NAMESPACE_URL, f"gabriel:{source.value}:{external_key}")


def image_urls(attachments: Iterable[object]) -> tuple[str, ...]:
    """Extract accessible image URLs from SDK attachment objects."""

    urls: list[str] = []
    for attachment in attachments:
        content_type = getattr(attachment, "content_type", None)
        url = getattr(attachment, "url", None)
        if (
            isinstance(content_type, str)
            and content_type.startswith("image/")
            and isinstance(url, str)
            and url.strip()
        ):
            urls.append(url.strip())
    return tuple(urls)


@dataclass(frozen=True, slots=True)
class SessionIdentity:
    """The persisted identity a channel message maps to."""

    session_id: UUID
    external_key: str


@dataclass(frozen=True, slots=True)
class ChannelInboundMessage:
    """The transport-independent shape of one inbound message."""

    source: SessionSource
    event_id: str
    conversation_id: str
    text_parts: tuple[str, ...]
    image_urls: tuple[str, ...]
    reply: ReplyFunction
    sender_name: str | None = None
    sender_id: str | None = None


def format_sender_line(
    message: ChannelInboundMessage,
    *,
    id_label: str = "id",
    name_max_chars: int = 64,
    id_max_chars: int = 128,
) -> str | None:
    """Render a channel's optional sender attribution line."""

    name = sanitize_reminder_field(message.sender_name, max_chars=name_max_chars)
    identifier = sanitize_reminder_field(message.sender_id, max_chars=id_max_chars)

    if name and identifier:
        return f"Sender: {name} ({id_label}: {identifier})"
    if name:
        return f"Sender: {name}"
    if identifier:
        return f"Sender: {id_label} {identifier}"
    return None


class ChatChannelHandler:
    """Run the shared inbound pipeline; subclasses supply channel specifics.

    Subclasses set ``channel_name``, ``reply_limits``, and ``_resolve_identity``,
    and may override ``_sender_line`` (extra runtime-reminder lines) and the
    user-visible copy properties.
    """

    channel_name: ClassVar[str] = "channel"
    reply_limits: ClassVar[dict[SessionSource, int]] = {}
    # Per-message character cap; channels with a larger native limit raise this.
    reply_chunk_chars: ClassVar[int] = _MAX_REPLY_CHARS

    # User-visible copy; a subclass overrides these for its own locale or policy.
    unsupported_message: str = _UNSUPPORTED_MESSAGE
    oversized_message: str = _OVERSIZED_INPUT_MESSAGE
    upstream_error_message: str = _UPSTREAM_ERROR_MESSAGE

    def __init__(
        self,
        *,
        app_timezone: str,
        service_scope: ServiceScope,
        event_store_scope: EventStoreScope,
        turn_options: TurnOptions,
    ) -> None:
        self._app_timezone = app_timezone
        self._service_scope = service_scope
        self._event_store_scope = event_store_scope
        self._turn_options = turn_options

    # --- subclass hooks -------------------------------------------------

    async def _resolve_identity(self, message: ChannelInboundMessage) -> SessionIdentity:
        raise NotImplementedError

    def _sender_line(self, message: ChannelInboundMessage) -> str | None:
        """Return one extra runtime-reminder line, or ``None``."""

        return None

    # --- shared pipeline ------------------------------------------------

    async def handle(self, message: ChannelInboundMessage) -> None:
        """Process one event exactly once and send its complete text response."""

        try:
            async with self._event_store_scope() as store:
                claimed = await store.claim(message.source, message.event_id)
        except Exception as exc:
            self._log_exception("event_claim_failed", message, error=exc)
            return

        if not claimed:
            logger.info(
                f"{self.channel_name}_event_duplicate",
                source=message.source.value,
                event_id=message.event_id,
            )
            return

        try:
            identity = await self._resolve_identity(message)
        except Exception as exc:
            self._log_exception("message_identity_failed", message, error=exc)
            await self._reply_or_log(message, self.upstream_error_message)
            await self._mark_failed(message, type(exc).__name__)
            return

        try:
            await self._dispatch(message, identity)
        except ChatUpstreamError as exc:
            logger.warning(
                f"{self.channel_name}_chat_upstream_failed",
                source=message.source.value,
                event_id=message.event_id,
                session_id=str(identity.session_id),
                error_type=type(exc).__name__,
            )
            await self._reply_or_log(message, self.upstream_error_message)
            await self._mark_failed(message, type(exc).__name__)
            return
        except Exception as exc:
            self._log_exception(
                "message_failed", message, error=exc, session_id=identity.session_id
            )
            await self._reply_or_log(message, self.upstream_error_message)
            await self._mark_failed(message, type(exc).__name__)
            return

        await self._mark_completed(message)
        logger.info(
            f"{self.channel_name}_message_processed",
            source=message.source.value,
            event_id=message.event_id,
            session_id=str(identity.session_id),
        )

    async def _dispatch(self, message: ChannelInboundMessage, identity: SessionIdentity) -> None:
        text_parts = tuple(text.strip() for text in message.text_parts if text.strip())
        image_urls = tuple(url.strip() for url in message.image_urls if url.strip())
        if not text_parts and not image_urls:
            await self._reply(message, self.unsupported_message)
            return

        parts: list[ContentPart] = [TextPart(text=text) for text in text_parts]
        parts.extend(ImageURLPart(image_url=ImageURL(url=url)) for url in image_urls)
        try:
            validate_user_contents(parts)
        except ValueError:
            await self._reply(message, self.oversized_message)
            return
        sender_line = self._sender_line(message)
        contents = append_runtime_reminder(
            parts,
            self._app_timezone,
            extra_lines=(sender_line,) if sender_line is not None else (),
        )
        async with self._service_scope() as service:
            reply = await service.send_message(
                identity.session_id,
                contents,
                options=self._turn_options,
                binding=SessionBinding(source=message.source, external_key=identity.external_key),
            )
        reply_text = plain_text_from_parts(parse_stored_parts(reply.message.contents))
        limit = self.reply_limits[message.source]
        for sequence, part in enumerate(
            split_reply(reply_text, limit, max_chars=self.reply_chunk_chars), start=1
        ):
            await message.reply(part, sequence)

    async def _reply(self, message: ChannelInboundMessage, content: str) -> None:
        await message.reply(content, 1)

    async def _reply_or_log(self, message: ChannelInboundMessage, content: str) -> None:
        try:
            await self._reply(message, content)
        except Exception as exc:
            logger.warning(
                f"{self.channel_name}_error_reply_failed",
                source=message.source.value,
                event_id=message.event_id,
                error_type=type(exc).__name__,
            )

    async def _mark_completed(self, message: ChannelInboundMessage) -> None:
        try:
            async with self._event_store_scope() as store:
                await store.mark_completed(message.source, message.event_id)
        except Exception as exc:
            logger.warning(
                f"{self.channel_name}_event_completion_failed",
                source=message.source.value,
                event_id=message.event_id,
                error_type=type(exc).__name__,
            )

    async def _mark_failed(self, message: ChannelInboundMessage, error_type: str) -> None:
        try:
            async with self._event_store_scope() as store:
                await store.mark_failed(message.source, message.event_id, error_type)
        except Exception as exc:
            logger.warning(
                f"{self.channel_name}_event_failure_mark_failed",
                source=message.source.value,
                event_id=message.event_id,
                error_type=type(exc).__name__,
            )

    def _log_exception(
        self,
        event: str,
        message: ChannelInboundMessage,
        *,
        error: BaseException,
        session_id: UUID | None = None,
    ) -> None:
        logger.exception(
            f"{self.channel_name}_{event}",
            source=message.source.value,
            event_id=message.event_id,
            session_id=str(session_id) if session_id is not None else None,
            error_type=type(error).__name__,
        )


def split_reply(text: str, max_parts: int, *, max_chars: int = _MAX_REPLY_CHARS) -> list[str]:
    """Split text into a bounded number of human-friendly messages."""

    normalized = text.strip()
    if not normalized:
        raise ValueError("A reply cannot be empty.")
    if max_parts < 1:
        raise ValueError("max_parts must be positive.")

    parts: list[str] = []
    remaining = normalized
    while remaining and len(parts) < max_parts:
        if len(remaining) <= max_chars:
            parts.append(remaining)
            remaining = ""
            break

        cut = remaining.rfind("\n", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars

        part = remaining[:cut].strip()
        if part:
            parts.append(part)
        remaining = remaining[cut:].strip()

    if remaining:
        available = max_chars - len(_TRUNCATED_SUFFIX)
        tail = parts[-1][:available].rstrip() if parts else ""
        suffix = _TRUNCATED_SUFFIX.strip()
        parts[-1] = f"{tail}\n\n{suffix}".strip()

    return parts


__all__ = [
    "ChannelInboundMessage",
    "ChatChannelHandler",
    "EventStoreScope",
    "InboundEventStore",
    "ReplyFunction",
    "ServiceScope",
    "SessionIdentity",
    "format_sender_line",
    "resolve_session_id",
    "split_reply",
]
