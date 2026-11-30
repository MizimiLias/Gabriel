"""Track the token cost of every stored message.

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-30 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The project is intentionally pre-1.0: existing history cannot be counted
    # without a full tiktoken backfill, so start from an empty message table.
    op.execute("TRUNCATE TABLE chat_messages")
    op.add_column(
        "chat_messages",
        sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.create_check_constraint(
        "token_count_non_negative",
        "chat_messages",
        "token_count >= 0",
    )


def downgrade() -> None:
    op.drop_constraint("ck_chat_messages_token_count_non_negative", "chat_messages", type_="check")
    op.drop_column("chat_messages", "token_count")
