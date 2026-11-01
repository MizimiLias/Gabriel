"""Rename chat message parts to contents.

Revision ID: 0009
Revises: 0008
Create Date: 2026-10-30 00:00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0009"
down_revision: str | Sequence[str] | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("parts_array", "chat_messages", type_="check")
    op.alter_column("chat_messages", "parts", new_column_name="contents")
    op.create_check_constraint(
        "contents_array",
        "chat_messages",
        "jsonb_typeof(contents) = 'array' AND jsonb_array_length(contents) > 0",
    )


def downgrade() -> None:
    op.drop_constraint("contents_array", "chat_messages", type_="check")
    op.alter_column("chat_messages", "contents", new_column_name="parts")
    op.create_check_constraint(
        "parts_array",
        "chat_messages",
        "jsonb_typeof(parts) = 'array' AND jsonb_array_length(parts) > 0",
    )
