"""Shared test doubles and settings helpers."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID, uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage

from app.agents.runtime import AgentEvent, AgentResult
from app.configs.settings import Settings
from app.domain.content import (
    ContentPart,
    TextPart,
    is_system_reminder_text,
    parse_stored_parts,
    plain_text_from_parts,
    preview_text_from_parts,
)
from app.domain.session import SessionSource
from app.domain.turn import SessionBinding, TurnOptions
from app.entities.chat_message import ChatMessage, MessageKind
from app.exceptions.chat import (
    ChatSessionNotFoundError,
    PersonaConflictError,
    PersonaNotFoundError,
    PersonaValidationError,
)
from app.prompts import TITLE_SYSTEM_PROMPT
from app.repositories.chat_repository import (
    ChatSessionMeta,
    ChatSessionSummaryRow,
    CompactionPlan,
    StoredHeaderMessage,
    StoredMessageDraft,
)
from app.repositories.persona_repository import (
    PersonaMessageDraft,
    PersonaMessageMutation,
    PersonaMessageRecord,
    PersonaRecord,
    PersonaSummaryRow,
)
from app.services.chat_service import ChatReply, ChatService, StreamEvent
from app.token_budget import count_message_tokens

CHANNEL_TURN_OPTIONS = TurnOptions(budget_tokens=200_000, generate_title=False)


def text_parts(text: str) -> list[ContentPart]:
    """Build one text part for service-level tests."""

    return [TextPart(text=text)]


def visible_message_text(message: BaseMessage) -> str:
    """Extract visible text from a LangChain message, excluding reminders."""

    if isinstance(message.content, str):
        return message.content
    return plain_text_from_parts(parse_stored_parts(message.content))


def reminder_text_from_parts(parts: Sequence[ContentPart | dict[str, Any]]) -> str:
    """Return the injected runtime reminder from a content-part list."""

    for part in parse_stored_parts(list(parts)):
        if isinstance(part, TextPart) and is_system_reminder_text(part.text):
            return part.text
    raise AssertionError("system reminder part not found")


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "db_host": "localhost",
        "db_password": "test-password",
        "chat_base_url": "https://example.invalid/v1",
        "chat_api_key": "test-key",
        "chat_model": "test-model",
        "qq_bot_enabled": False,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeChatModel:
    """Minimal async chat model that captures the messages it receives."""

    def __init__(
        self,
        response: str = "Hello from the fake model.",
        *,
        fail: bool = False,
        chunks: list[str] | None = None,
        title_response: str = "Test conversation",
        fail_title: bool = False,
    ) -> None:
        self.response = response
        self.fail = fail
        self.chunks = chunks or ["Hello", " ", "world"]
        self.title_response = title_response
        self.fail_title = fail_title
        self.title_calls = 0
        self.last_messages: list[BaseMessage] = []
        self.calls: list[list[BaseMessage]] = []

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.last_messages = messages
        self.calls.append(messages)
        if messages and messages[0].text == TITLE_SYSTEM_PROMPT:
            self.title_calls += 1
            if self.fail_title:
                raise RuntimeError("title provider failed")
            return AIMessage(content=self.title_response)
        if self.fail:
            raise RuntimeError("provider failed")
        return AIMessage(content=self.response)

    async def astream(self, messages: list[BaseMessage]) -> AsyncIterator[AIMessageChunk]:
        self.last_messages = messages
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("provider failed")
        for chunk in self.chunks:
            yield AIMessageChunk(content=chunk)

    def as_base_chat_model(self) -> BaseChatModel:
        return cast(BaseChatModel, self)


class FakeChatAgent:
    """Agent double that replays a scripted result or event stream."""

    def __init__(
        self,
        *,
        result: AgentResult | None = None,
        events: list[AgentEvent] | None = None,
        fail: bool = False,
    ) -> None:
        self.result = result or AgentResult(text="Agent answer", trace=[])
        self.events = events or []
        self.fail = fail
        self.calls: list[list[BaseMessage]] = []
        self.last_messages: list[BaseMessage] = []

    async def invoke(self, messages: list[BaseMessage]) -> AgentResult:
        self.last_messages = messages
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("agent failed")
        return self.result

    async def stream(self, messages: list[BaseMessage]) -> AsyncIterator[AgentEvent]:
        self.last_messages = messages
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("agent failed")
        for event in self.events:
            yield event


class FakeChatRepository:
    """In-memory repository matching the interface used by ChatService."""

    def __init__(self) -> None:
        self.messages: dict[UUID, list[ChatMessage]] = {}
        self.titles: dict[UUID, str | None] = {}
        self.sources: dict[UUID, SessionSource] = {}
        self.external_keys: dict[UUID, str | None] = {}
        self.persona_ids: dict[UUID, UUID | None] = {}
        self.persona_names: dict[UUID, str] = {}
        self.saved_exchanges: list[tuple[UUID, list[dict[str, Any]], list[dict[str, Any]]]] = []
        self.saved_traces: list[list[StoredMessageDraft]] = []

    async def end_read_transaction(self) -> None:
        """The fake has no transaction to release."""

    def _active_messages(self, session_id: UUID) -> list[ChatMessage]:
        return [row for row in self.messages.get(session_id, []) if row.deleted_at is None]

    async def get_recent_messages(self, session_id: UUID, limit: int) -> list[ChatMessage]:
        return self._active_messages(session_id)[-limit:]

    async def get_all_messages(self, session_id: UUID) -> list[ChatMessage]:
        return self._active_messages(session_id)

    async def get_history(
        self, session_id: UUID, limit: int
    ) -> tuple[str | None, list[ChatMessage]]:
        if session_id not in self.messages:
            raise ChatSessionNotFoundError("The requested chat session does not exist.")
        return self.titles.get(session_id), self._active_messages(session_id)[-limit:]

    async def get_session_meta(self, session_id: UUID) -> ChatSessionMeta | None:
        if session_id not in self.messages:
            return None
        return ChatSessionMeta(
            title=self.titles.get(session_id),
            persona_id=self.persona_ids.get(session_id),
        )

    async def list_sessions(
        self, source: SessionSource = SessionSource.WEB
    ) -> list[ChatSessionSummaryRow]:
        rows: list[ChatSessionSummaryRow] = []
        for session_id in self.messages:
            if self.sources.get(session_id, SessionSource.WEB) != source:
                continue
            messages = self._active_messages(session_id)
            if not messages:
                continue
            last_message = messages[-1]
            persona_id = self.persona_ids.get(session_id)
            rows.append(
                ChatSessionSummaryRow(
                    session_id=session_id,
                    title=self.titles.get(session_id),
                    source=source,
                    created_at=messages[0].created_at,
                    updated_at=last_message.created_at,
                    message_count=len(messages),
                    last_message_preview=preview_text_from_parts(
                        parse_stored_parts(last_message.contents)
                    )[:160],
                    persona_id=persona_id,
                    persona_name=(
                        self.persona_names.get(persona_id) if persona_id is not None else None
                    ),
                )
            )
        return sorted(rows, key=lambda row: row.updated_at, reverse=True)

    async def save_exchange(
        self,
        *,
        session_id: UUID,
        user_contents: list[dict[str, Any]],
        assistant_contents: list[dict[str, Any]] | None,
        assistant_message_id: UUID | None,
        trace_messages: Sequence[StoredMessageDraft] = (),
        header_messages: Sequence[StoredHeaderMessage] = (),
        title: str | None = None,
        source: SessionSource = SessionSource.WEB,
        external_key: str | None = None,
        persona_id: UUID | None = None,
        compaction: CompactionPlan | None = None,
    ) -> ChatMessage | None:
        now = datetime.now(UTC)
        created = session_id not in self.messages
        existing = self.messages.setdefault(session_id, [])
        next_sequence = max((row.sequence or 0 for row in existing), default=0) + 1
        header_rows = [
            ChatMessage(
                id=uuid4(),
                session_id=session_id,
                role=header.role,
                kind=MessageKind.PERSONA.value,
                contents=header.contents,
                token_count=count_message_tokens(header.role, header.contents),
                sequence=next_sequence + offset,
                created_at=now,
            )
            for offset, header in enumerate(header_messages)
        ]
        next_sequence += len(header_rows)
        user_message = ChatMessage(
            id=uuid4(),
            session_id=session_id,
            role="user",
            kind=MessageKind.DIALOGUE.value,
            contents=user_contents,
            token_count=count_message_tokens("user", user_contents),
            sequence=next_sequence,
            created_at=now,
        )
        next_sequence += 1
        trace_messages = list(trace_messages)
        trace_rows = [
            ChatMessage(
                id=uuid4(),
                session_id=session_id,
                role=draft.role,
                kind=MessageKind.DIALOGUE.value,
                contents=draft.contents,
                token_count=count_message_tokens(draft.role, draft.contents),
                sequence=next_sequence + offset,
                created_at=now,
            )
            for offset, draft in enumerate(trace_messages)
        ]
        assistant_message = (
            ChatMessage(
                id=assistant_message_id,
                session_id=session_id,
                role="assistant",
                kind=MessageKind.DIALOGUE.value,
                contents=assistant_contents,
                token_count=count_message_tokens("assistant", assistant_contents),
                sequence=next_sequence + len(trace_messages),
                created_at=now,
            )
            if assistant_contents is not None and assistant_message_id is not None
            else None
        )
        summary_row = (
            ChatMessage(
                id=uuid4(),
                session_id=session_id,
                role="system",
                kind=MessageKind.SUMMARY.value,
                contents=compaction.summary_contents,
                token_count=count_message_tokens("system", compaction.summary_contents),
                sequence=compaction.sequence,
                created_at=now,
            )
            if compaction is not None
            else None
        )
        if compaction is not None:
            summarized = set(compaction.summarized_message_ids)
            for row in existing:
                if row.id in summarized:
                    row.deleted_at = now
        self.messages.setdefault(session_id, []).extend(
            [
                *(header_rows if created else []),
                *([summary_row] if summary_row is not None else []),
                user_message,
                *trace_rows,
                *([assistant_message] if assistant_message is not None else []),
            ]
        )
        self.messages[session_id].sort(key=lambda row: row.sequence or 0)
        self.titles.setdefault(session_id, title)
        self.sources.setdefault(session_id, source)
        self.external_keys.setdefault(session_id, external_key)
        self.persona_ids.setdefault(session_id, persona_id)
        self.saved_exchanges.append((session_id, user_contents, assistant_contents or []))
        self.saved_traces.append(trace_messages)
        return assistant_message

    async def update_session_title(self, session_id: UUID, title: str) -> ChatSessionSummaryRow:
        if session_id not in self.messages:
            raise ChatSessionNotFoundError("The requested chat session does not exist.")
        self.titles[session_id] = title
        rows = await self.list_sessions(self.sources.get(session_id, SessionSource.WEB))
        return next(row for row in rows if row.session_id == session_id)

    async def next_sequence_near(
        self,
        session_id: UUID,
        sequence: int,
        *,
        releasing_ids: Sequence[UUID] = (),
    ) -> int:
        # Mirror the repository: only active rows reserve a sequence slot, and rows
        # about to be soft-deleted in the same transaction release theirs.
        releasing = set(releasing_ids)
        occupied = {
            row.sequence
            for row in self.messages.get(session_id, [])
            if row.sequence is not None and row.deleted_at is None and row.id not in releasing
        }
        candidate = sequence
        while candidate in occupied:
            candidate -= 1
        if candidate < 1:
            candidate = sequence
            while candidate in occupied:
                candidate += 1
        return candidate

    async def delete_session(self, session_id: UUID) -> None:
        self.messages.pop(session_id, None)
        self.titles.pop(session_id, None)


class FakePersonaRepository:
    """In-memory repository matching the interface used by PersonaService."""

    def __init__(self) -> None:
        self.personas: dict[UUID, PersonaRecord] = {}

    async def get(self, persona_id: UUID) -> PersonaRecord | None:
        return self.personas.get(persona_id)

    async def list_all(self) -> list[PersonaSummaryRow]:
        return [
            PersonaSummaryRow(
                persona_id=record.persona_id,
                name=record.name,
                description=record.description,
                message_count=len(record.messages),
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
            for record in sorted(self.personas.values(), key=lambda item: item.name)
        ]

    async def create(
        self,
        *,
        name: str,
        description: str | None,
        system_prompt: str,
        messages: list[PersonaMessageDraft],
    ) -> PersonaRecord:
        if any(record.name == name for record in self.personas.values()):
            raise PersonaConflictError("A persona with this name already exists.")
        now = datetime.now(UTC)
        persona_id = uuid4()
        record = PersonaRecord(
            persona_id=persona_id,
            name=name,
            description=description,
            system_prompt=system_prompt,
            messages=tuple(
                PersonaMessageRecord(
                    id=uuid4(),
                    position=position,
                    role=draft.role,
                    content=draft.content,
                )
                for position, draft in enumerate(messages)
            ),
            created_at=now,
            updated_at=now,
        )
        self.personas[persona_id] = record
        return record

    async def update_with_messages(
        self,
        persona_id: UUID,
        *,
        name: str,
        description: str | None,
        system_prompt: str,
        messages: list[PersonaMessageMutation],
    ) -> PersonaRecord:
        current = self.personas.get(persona_id)
        if current is None:
            raise PersonaNotFoundError("The requested persona does not exist.")
        if any(
            record.persona_id != persona_id and record.name == name
            for record in self.personas.values()
        ):
            raise PersonaConflictError("A persona with this name already exists.")

        retained_count = 0
        saw_new_message = False
        seen_ids: set[UUID] = set()
        for mutation in messages:
            if mutation.id is None:
                saw_new_message = True
                continue
            if saw_new_message:
                raise PersonaValidationError("New preset messages must be appended at the end.")
            if mutation.id in seen_ids:
                raise PersonaValidationError("A preset message ID cannot appear more than once.")
            if (
                retained_count >= len(current.messages)
                or current.messages[retained_count].id != mutation.id
            ):
                raise PersonaValidationError(
                    "Existing preset messages must keep their original order."
                )
            seen_ids.add(mutation.id)
            retained_count += 1

        updated_messages = [
            PersonaMessageRecord(
                id=current.messages[index].id,
                position=index,
                role=mutation.role,
                content=mutation.content,
            )
            for index, mutation in enumerate(messages[:retained_count])
        ]
        updated_messages.extend(
            PersonaMessageRecord(
                id=uuid4(),
                position=position,
                role=mutation.role,
                content=mutation.content,
            )
            for position, mutation in enumerate(messages[retained_count:], start=retained_count)
        )
        updated = replace(
            current,
            name=name,
            description=description,
            system_prompt=system_prompt,
            messages=tuple(updated_messages),
            updated_at=datetime.now(UTC),
        )
        self.personas[persona_id] = updated
        return updated

    async def delete(self, persona_id: UUID) -> None:
        if persona_id not in self.personas:
            raise PersonaNotFoundError("The requested persona does not exist.")
        del self.personas[persona_id]


class ChatServiceAdapter:
    """Adapt the channel-neutral service API to the old test call shape."""

    def __init__(self, service: ChatService, settings: Settings) -> None:
        self._service = service
        self._settings = settings

    def _options(self, source: SessionSource) -> TurnOptions:
        cap = (
            self._settings.chat_context_max_tokens_web
            if source is SessionSource.WEB
            else self._settings.chat_context_max_tokens
        )
        return TurnOptions(budget_tokens=cap, generate_title=source is SessionSource.WEB)

    async def send_message(
        self,
        session_id: UUID,
        contents: list[ContentPart],
        *,
        source: SessionSource = SessionSource.WEB,
        external_key: str | None = None,
        persona_id: UUID | None = None,
    ) -> ChatReply:
        return await self._service.send_message(
            session_id,
            contents,
            options=self._options(source),
            binding=SessionBinding(source=source, external_key=external_key),
            persona_id=persona_id,
        )

    def stream_message(
        self,
        session_id: UUID,
        contents: list[ContentPart],
        *,
        source: SessionSource = SessionSource.WEB,
        external_key: str | None = None,
        persona_id: UUID | None = None,
    ) -> AsyncIterator[StreamEvent]:
        return self._service.stream_message(
            session_id,
            contents,
            options=self._options(source),
            binding=SessionBinding(source=source, external_key=external_key),
            persona_id=persona_id,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._service, name)
