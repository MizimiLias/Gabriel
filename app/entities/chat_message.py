"""Chat message entity."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PostgreSQLUUID
from sqlalchemy.orm import Mapped, mapped_column

from app.entities.base import Base


class MessageRole(StrEnum):
    """Every role that can be persisted in a chat history."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class MessageKind(StrEnum):
    """What a stored row means for compaction and rendering."""

    DIALOGUE = "dialogue"
    PERSONA = "persona"
    SUMMARY = "summary"


_ROLE_VALUES = ", ".join(f"'{role.value}'" for role in MessageRole)
_KIND_VALUES = ", ".join(f"'{kind.value}'" for kind in MessageKind)


class ChatMessage(Base):
    """A persisted chat history row: a user turn, model output, tool trace, or header."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        CheckConstraint(f"role IN ({_ROLE_VALUES})", name="valid_role"),
        CheckConstraint(f"kind IN ({_KIND_VALUES})", name="valid_kind"),
        CheckConstraint(
            "jsonb_typeof(contents) = 'array' AND jsonb_array_length(contents) > 0",
            name="contents_array",
        ),
        CheckConstraint("token_count >= 0", name="token_count_non_negative"),
        Index("ix_chat_messages_session_sequence", "session_id", "sequence"),
        Index(
            "ix_chat_messages_active",
            "session_id",
            "sequence",
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )

    id: Mapped[UUID] = mapped_column(PostgreSQLUUID(as_uuid=True), primary_key=True, default=uuid4)
    session_id: Mapped[UUID] = mapped_column(
        PostgreSQLUUID(as_uuid=True),
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    sequence: Mapped[int] = mapped_column(BigInteger, Identity(), nullable=False)

    role: Mapped[str] = mapped_column(String(16), nullable=False)
    kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default=MessageKind.DIALOGUE.value
    )

    contents: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
