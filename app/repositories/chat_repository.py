"""Persistence operations for chat sessions and messages."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast
from uuid import UUID

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.content import (
    parse_stored_parts,
    preview_text_from_parts,
    validate_message_parts,
    validate_tool_pairing,
)
from app.domain.session import SessionSource
from app.entities.chat_message import ChatMessage
from app.entities.chat_session import ChatSession
from app.entities.persona import Persona
from app.exceptions.chat import ChatSessionNotFoundError
from app.token_budget import count_message_tokens


@dataclass(frozen=True, slots=True)
class ChatSessionSummaryRow:
    """Database projection used to build the session sidebar."""

    session_id: UUID
    title: str | None
    source: SessionSource
    created_at: datetime
    updated_at: datetime
    message_count: int
    last_message_preview: str
    persona_id: UUID | None = None
    persona_name: str | None = None


@dataclass(frozen=True, slots=True)
class ChatSessionMeta:
    """Session attributes needed before assembling a model request."""

    title: str | None
    persona_id: UUID | None


@dataclass(frozen=True, slots=True)
class StoredMessageDraft:
    """One intermediate agent message persisted inside a turn."""

    role: Literal["assistant", "tool"]
    contents: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class StoredHeaderMessage:
    """One persona snapshot row written when a session is created."""

    role: Literal["system", "user", "assistant"]
    contents: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    """A summary to persist atomically with the turn that triggered it."""

    summary_contents: list[dict[str, Any]]
    summarized_message_ids: tuple[UUID, ...]
    sequence: int


class ChatRepository:
    """Database gateway for chat state."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def end_read_transaction(self) -> None:
        """Release the read transaction before a long model call.

        ``expire_on_commit=False`` keeps loaded ORM objects usable afterwards.
        """

        try:
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            raise

    async def get_recent_messages(self, session_id: UUID, limit: int) -> list[ChatMessage]:
        """Return the most recent active messages in chronological order."""

        statement = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id, ChatMessage.deleted_at.is_(None))
            .order_by(ChatMessage.sequence.desc())
            .limit(limit)
        )
        result = await self._session.scalars(statement)
        return list(reversed(result.all()))

    async def get_all_messages(self, session_id: UUID) -> list[ChatMessage]:
        """Return every active message of a session in chronological order."""

        statement = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id, ChatMessage.deleted_at.is_(None))
            .order_by(ChatMessage.sequence)
        )
        result = await self._session.scalars(statement)
        return list(result.all())

    async def next_sequence_near(
        self,
        session_id: UUID,
        sequence: int,
        *,
        releasing_ids: Sequence[UUID] = (),
    ) -> int:
        """Return ``sequence`` if it is free, else the closest free value either side.

        Only active rows reserve a slot: a soft-deleted row keeps its sequence value
        but is not replayed, so its slot is safe to reuse. ``releasing_ids`` names
        rows that are about to be soft-deleted in the same transaction, so their
        slots count as free — otherwise a compaction could never place its summary
        in the gap the summarized rows leave behind.
        """

        statement = select(ChatMessage.sequence).where(
            ChatMessage.session_id == session_id,
            ChatMessage.deleted_at.is_(None),
        )
        if releasing_ids:
            statement = statement.where(ChatMessage.id.not_in(list(releasing_ids)))
        occupied = set((await self._session.scalars(statement)).all())
        candidate = sequence
        while candidate in occupied:
            candidate -= 1
        if candidate < 1:
            candidate = sequence
            while candidate in occupied:
                candidate += 1
        return candidate

    async def get_history(
        self, session_id: UUID, limit: int
    ) -> tuple[str | None, list[ChatMessage]]:
        """Return a session title and recent history, raising when unknown."""

        row = (
            await self._session.execute(
                select(ChatSession.session_id, ChatSession.title).where(
                    ChatSession.session_id == session_id
                )
            )
        ).first()
        if row is None:
            raise ChatSessionNotFoundError("The requested chat session does not exist.")
        return row.title, await self.get_recent_messages(session_id, limit)

    async def get_session_meta(self, session_id: UUID) -> ChatSessionMeta | None:
        """Return session attributes; None means the session does not exist."""

        row = (
            await self._session.execute(
                select(
                    ChatSession.title,
                    ChatSession.persona_id,
                ).where(ChatSession.session_id == session_id)
            )
        ).first()
        if row is None:
            return None
        return ChatSessionMeta(title=row.title, persona_id=row.persona_id)

    def _summary_select(self) -> Any:
        """Build the shared session-summary projection."""

        message_count = (
            select(func.count(ChatMessage.id))
            .where(
                ChatMessage.session_id == ChatSession.session_id,
                ChatMessage.deleted_at.is_(None),
            )
            .correlate(ChatSession)
            .scalar_subquery()
        )
        latest_contents = (
            select(ChatMessage.contents)
            .where(
                ChatMessage.session_id == ChatSession.session_id,
                ChatMessage.deleted_at.is_(None),
            )
            .order_by(ChatMessage.sequence.desc())
            .limit(1)
            .correlate(ChatSession)
            .scalar_subquery()
        )
        return select(
            ChatSession.session_id,
            ChatSession.title,
            ChatSession.source,
            ChatSession.persona_id,
            Persona.name.label("persona_name"),
            ChatSession.created_at,
            ChatSession.updated_at,
            message_count.label("message_count"),
            latest_contents.label("latest_contents"),
        ).outerjoin(Persona, Persona.persona_id == ChatSession.persona_id)

    @staticmethod
    def _summary_row(row: Any) -> ChatSessionSummaryRow:
        """Map one summary projection row."""

        return ChatSessionSummaryRow(
            session_id=row.session_id,
            title=row.title,
            source=SessionSource(row.source),
            created_at=row.created_at,
            updated_at=row.updated_at,
            message_count=row.message_count,
            last_message_preview=preview_text_from_parts(
                parse_stored_parts(cast(list[dict[str, Any]], row.latest_contents or []))
            )[:160],
            persona_id=row.persona_id,
            persona_name=row.persona_name,
        )

    async def list_sessions(
        self, source: SessionSource = SessionSource.WEB
    ) -> list[ChatSessionSummaryRow]:
        """Return session summaries for one source ordered by recent activity."""

        statement = (
            self._summary_select()
            .where(ChatSession.source == source.value)
            .order_by(ChatSession.updated_at.desc())
        )
        rows = (await self._session.execute(statement)).all()
        return [self._summary_row(row) for row in rows]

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
        """Atomically store one turn and return its final assistant message, if any.

        ``assistant_contents=None`` stores a partial turn (user message plus tool
        trace) when the agent stops before producing a final answer.

        ``header_messages`` is the persona snapshot written for a brand-new session.
        Only the transaction that actually creates the session row writes it, so two
        concurrent first turns cannot duplicate the header.

        ``compaction`` is applied in the same transaction: the summary row is inserted
        and the rows it replaces are soft-deleted only when the turn succeeds.
        """

        parsed_trace = [
            (draft.role, parse_stored_parts(draft.contents)) for draft in trace_messages
        ]
        for role, contents in [(header.role, header.contents) for header in header_messages] + [
            ("user", user_contents),
            ("assistant", assistant_contents or []),
        ]:
            if contents:
                validate_message_parts(role, parse_stored_parts(contents))
        for role, parts in parsed_trace:
            validate_message_parts(role, parts)
        validate_tool_pairing(parsed_trace)
        if compaction is not None:
            validate_message_parts("system", parse_stored_parts(compaction.summary_contents))

        now = datetime.now(UTC)
        insert_session = (
            postgresql_insert(ChatSession)
            .values(
                session_id=session_id,
                title=title,
                source=source.value,
                external_key=external_key,
                persona_id=persona_id,
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(index_elements=[ChatSession.session_id])
            .returning(ChatSession.session_id)
        )
        touch_session = (
            update(ChatSession).where(ChatSession.session_id == session_id).values(updated_at=now)
        )

        header_rows = [
            ChatMessage(
                session_id=session_id,
                role=header.role,
                kind="persona",
                contents=header.contents,
                token_count=count_message_tokens(header.role, header.contents),
                created_at=now,
            )
            for header in header_messages
        ]
        user_message = ChatMessage(
            session_id=session_id,
            role="user",
            contents=user_contents,
            token_count=count_message_tokens("user", user_contents),
            created_at=now,
        )
        trace_rows = [
            ChatMessage(
                session_id=session_id,
                role=draft.role,
                contents=draft.contents,
                token_count=count_message_tokens(draft.role, draft.contents),
                created_at=now,
            )
            for draft in trace_messages
        ]
        assistant_message = (
            ChatMessage(
                id=assistant_message_id,
                session_id=session_id,
                role="assistant",
                contents=assistant_contents,
                token_count=count_message_tokens("assistant", assistant_contents),
                created_at=now,
            )
            if assistant_contents is not None and assistant_message_id is not None
            else None
        )
        summary_row = (
            ChatMessage(
                session_id=session_id,
                role="system",
                kind="summary",
                contents=compaction.summary_contents,
                sequence=compaction.sequence,
                token_count=count_message_tokens("system", compaction.summary_contents),
                created_at=now,
            )
            if compaction is not None
            else None
        )

        try:
            created = await self._session.scalar(insert_session)
            if created is None:
                await self._session.execute(touch_session)
            if compaction is not None and compaction.summarized_message_ids:
                await self._session.execute(
                    update(ChatMessage)
                    .where(ChatMessage.id.in_(list(compaction.summarized_message_ids)))
                    .values(deleted_at=now)
                )
            self._session.add_all(
                [
                    *(header_rows if created is not None else []),
                    *([summary_row] if summary_row is not None else []),
                    user_message,
                    *trace_rows,
                    *([assistant_message] if assistant_message is not None else []),
                ]
            )
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            raise
        return assistant_message

    async def update_session_title(self, session_id: UUID, title: str) -> ChatSessionSummaryRow:
        """Rename one session and return its updated summary."""

        now = datetime.now(UTC)
        statement = (
            update(ChatSession)
            .where(ChatSession.session_id == session_id)
            .values(title=title, updated_at=now)
            .returning(ChatSession.session_id)
        )
        try:
            renamed = await self._session.scalar(statement)
            if renamed is None:
                raise ChatSessionNotFoundError("The requested chat session does not exist.")

            row = (
                await self._session.execute(
                    self._summary_select().where(ChatSession.session_id == session_id)
                )
            ).first()
            assert row is not None
            await self._session.commit()
            return self._summary_row(row)
        except Exception:
            await self._session.rollback()
            raise

    async def delete_session(self, session_id: UUID) -> None:
        """Delete a session and all messages through the database cascade."""

        try:
            await self._session.execute(
                delete(ChatSession).where(ChatSession.session_id == session_id)
            )
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            raise
