"""Chat message entity metadata tests."""

from sqlalchemy.dialects import postgresql

from app.entities.chat_message import ChatMessage


def _check_expression(name: str) -> str:
    constraints = {
        constraint.name: str(constraint.sqltext)
        for constraint in ChatMessage.__table__.constraints
        if hasattr(constraint, "sqltext")
    }
    return constraints[name]


def test_chat_message_valid_role_allows_system() -> None:
    expression = _check_expression("ck_chat_messages_valid_role")

    assert "'system'" in expression


def test_chat_message_kind_distinguishes_persona_and_summary() -> None:
    expression = _check_expression("ck_chat_messages_valid_kind")

    assert "'dialogue'" in expression
    assert "'persona'" in expression
    assert "'summary'" in expression


def test_chat_message_kind_defaults_to_dialogue() -> None:
    column = ChatMessage.__table__.c.kind

    assert column.nullable is False
    assert column.default is not None
    assert column.default.arg == "dialogue"


def test_chat_message_soft_delete_column_exists() -> None:
    column = ChatMessage.__table__.c.deleted_at

    assert column.nullable is True


def test_chat_message_active_index_is_partial() -> None:
    index = next(
        index for index in ChatMessage.__table__.indexes if index.name == "ix_chat_messages_active"
    )
    compiled = str(
        index.dialect_options["postgresql"]["where"].compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )

    assert [column.name for column in index.columns] == ["session_id", "sequence"]
    assert "deleted_at IS NULL" in compiled
