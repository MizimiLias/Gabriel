"""Add message kinds, the system role, and soft deletion.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-13 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("valid_role", "chat_messages", type_="check")
    op.create_check_constraint(
        "valid_role",
        "chat_messages",
        "role IN ('user', 'assistant', 'tool', 'system')",
    )
    op.add_column(
        "chat_messages",
        sa.Column("kind", sa.String(length=16), nullable=False, server_default="dialogue"),
    )
    op.create_check_constraint(
        "valid_kind",
        "chat_messages",
        "kind IN ('dialogue', 'persona', 'summary')",
    )
    op.add_column(
        "chat_messages",
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_chat_messages_active",
        "chat_messages",
        ["session_id", "sequence"],
        unique=False,
        postgresql_where=sa.text("deleted_at IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_chat_messages_active", table_name="chat_messages")
    op.drop_column("chat_messages", "deleted_at")
    op.drop_constraint("valid_kind", "chat_messages", type_="check")
    op.drop_column("chat_messages", "kind")
    op.execute("DELETE FROM chat_messages WHERE role = 'system'")
    op.drop_constraint("valid_role", "chat_messages", type_="check")
    op.create_check_constraint(
        "valid_role",
        "chat_messages",
        "role IN ('user', 'assistant', 'tool')",
    )
