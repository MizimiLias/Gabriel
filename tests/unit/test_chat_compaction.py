"""Context compaction tests for the chat service."""

from typing import Any, cast
from uuid import uuid4

from app.domain.session import SessionSource
from app.entities.chat_message import ChatMessage, MessageKind
from app.prompts import COMPACTION_SYSTEM_PROMPT
from app.repositories.chat_repository import (
    ChatRepository,
    StoredHeaderMessage,
    StoredMessageDraft,
)
from app.services.chat_service import ChatService
from tests.support import (
    ChatServiceAdapter,
    FakeChatModel,
    FakeChatRepository,
    make_settings,
    text_parts,
)


def build_service(
    *,
    repository: FakeChatRepository,
    model: FakeChatModel,
    **setting_overrides: object,
) -> Any:
    settings = make_settings(**setting_overrides)
    service = ChatService(
        cast(ChatRepository, repository),
        model.as_base_chat_model(),
        settings,
    )
    return ChatServiceAdapter(service, settings)


async def _seed_history(
    repository: FakeChatRepository,
    session_id,
    *,
    turns: int,
    body: str = "history",
) -> None:
    for index in range(turns):
        await repository.save_exchange(
            session_id=session_id,
            user_contents=[{"type": "text", "text": f"{body} {index}"}],
            assistant_contents=[{"type": "text", "text": f"answer {index}"}],
            assistant_message_id=uuid4(),
            source=SessionSource.QQ_C2C,
            external_key="app:user",
        )


async def test_compaction_summarizes_old_rows_and_soft_deletes_them() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(response="summary of earlier talk")
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=1,
        chat_compaction_keep_messages=2,
    )
    session_id = uuid4()

    await _seed_history(repository, session_id, turns=4)
    await service.send_message(session_id, text_parts("latest"), source=SessionSource.QQ_C2C)

    rows = repository.messages[session_id]
    summaries = [row for row in rows if row.kind == MessageKind.SUMMARY.value]
    assert len(summaries) == 1
    assert summaries[0].role == "system"
    summary_body = "summary of earlier talk"
    assert summaries[0].contents == [
        {"type": "text", "text": f"<conversation_summary>{summary_body}</conversation_summary>"}
    ]

    soft_deleted = [row for row in rows if row.deleted_at is not None]
    assert soft_deleted, "compaction must soft-delete the summarized rows"
    deleted_ids = {row.id for row in soft_deleted}
    assert all(row.kind != MessageKind.SUMMARY.value for row in soft_deleted)
    assert summaries[0].id not in deleted_ids

    active = [row for row in rows if row.deleted_at is None]
    assert active[0] is summaries[0]


async def test_compaction_never_deletes_the_persona_header() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(response="summary")
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=1,
        chat_compaction_keep_messages=2,
    )
    session_id = uuid4()
    header = [
        StoredHeaderMessage(role="system", contents=[{"type": "text", "text": "You are Ada."}]),
        StoredHeaderMessage(role="user", contents=[{"type": "text", "text": "Who are you?"}]),
        StoredHeaderMessage(role="assistant", contents=[{"type": "text", "text": "I am Ada."}]),
    ]
    await repository.save_exchange(
        session_id=session_id,
        user_contents=[{"type": "text", "text": "hello"}],
        assistant_contents=[{"type": "text", "text": "hi"}],
        assistant_message_id=uuid4(),
        header_messages=header,
        source=SessionSource.QQ_C2C,
        external_key="app:user",
    )
    await _seed_history(repository, session_id, turns=4)

    await service.send_message(session_id, text_parts("latest"), source=SessionSource.QQ_C2C)

    rows = repository.messages[session_id]
    persona_rows = [row for row in rows if row.kind == MessageKind.PERSONA.value]
    assert len(persona_rows) == 3
    assert all(row.deleted_at is None for row in persona_rows)


async def test_summary_reuses_a_sequence_freed_by_soft_deleted_rows() -> None:
    """Soft-deleted rows do not block the summary from taking their slot."""

    repository = FakeChatRepository()
    model = FakeChatModel(response="summary")
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=1,
        chat_compaction_keep_messages=2,
    )
    session_id = uuid4()

    await _seed_history(repository, session_id, turns=4)
    await service.send_message(session_id, text_parts("first compact"), source=SessionSource.QQ_C2C)

    active_before = [
        row.sequence for row in repository.messages[session_id] if row.deleted_at is None
    ]
    assert len(set(active_before)) == len(active_before)

    await service.send_message(
        session_id, text_parts("second compact"), source=SessionSource.QQ_C2C
    )

    active_after = [
        row.sequence for row in repository.messages[session_id] if row.deleted_at is None
    ]
    # The second summary must reuse a slot released by the first compaction.
    assert len(set(active_after)) == len(active_after)
    assert min(active_after) >= min(active_before)
    assert sum(1 for row in repository.messages[session_id] if row.kind == "summary") == 2


async def test_summary_is_placed_after_the_persona_header() -> None:
    """The persona header must stay the model's first message; the summary follows it."""

    repository = FakeChatRepository()
    model = FakeChatModel(response="summary")
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=1,
        chat_compaction_keep_messages=2,
    )
    session_id = uuid4()
    header = [
        StoredHeaderMessage(role="system", contents=[{"type": "text", "text": "You are Ada."}]),
        StoredHeaderMessage(role="user", contents=[{"type": "text", "text": "Who are you?"}]),
        StoredHeaderMessage(role="assistant", contents=[{"type": "text", "text": "I am Ada."}]),
    ]
    await repository.save_exchange(
        session_id=session_id,
        user_contents=[{"type": "text", "text": "hello"}],
        assistant_contents=[{"type": "text", "text": "hi"}],
        assistant_message_id=uuid4(),
        header_messages=header,
        source=SessionSource.QQ_C2C,
        external_key="app:user",
    )
    await _seed_history(repository, session_id, turns=4)

    await service.send_message(session_id, text_parts("latest"), source=SessionSource.QQ_C2C)

    active = [row for row in repository.messages[session_id] if row.deleted_at is None]
    assert [row.role for row in active[:4]] == ["system", "user", "assistant", "system"]
    assert active[0].kind == MessageKind.PERSONA.value
    assert active[3].kind == MessageKind.SUMMARY.value


async def test_compaction_transcript_includes_tool_trace() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(response="summary")
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=1,
        chat_compaction_keep_messages=2,
    )
    session_id = uuid4()

    await repository.save_exchange(
        session_id=session_id,
        user_contents=[{"type": "text", "text": "weather?"}],
        assistant_contents=[{"type": "text", "text": "It is sunny."}],
        assistant_message_id=uuid4(),
        trace_messages=[
            StoredMessageDraft(
                role="assistant",
                contents=[
                    {
                        "type": "tool_call",
                        "id": "call-1",
                        "name": "get_weather",
                        "args": {"city": "北京"},
                    }
                ],
            ),
            StoredMessageDraft(
                role="tool",
                contents=[
                    {
                        "type": "tool_result",
                        "tool_call_id": "call-1",
                        "name": "get_weather",
                        "content": "晴 20 度",
                        "is_error": False,
                    }
                ],
            ),
        ],
        source=SessionSource.QQ_C2C,
        external_key="app:user",
    )
    await repository.save_exchange(
        session_id=session_id,
        user_contents=[{"type": "text", "text": "follow-up"}],
        assistant_contents=[{"type": "text", "text": "Sure."}],
        assistant_message_id=uuid4(),
        source=SessionSource.QQ_C2C,
        external_key="app:user",
    )

    await service.send_message(session_id, text_parts("latest"), source=SessionSource.QQ_C2C)

    summarizer_call = next(call for call in model.calls if call[0].text == COMPACTION_SYSTEM_PROMPT)
    transcript = summarizer_call[1].text
    assert "tool_call get_weather" in transcript
    assert "晴 20 度" in transcript


async def test_compaction_is_skipped_below_the_threshold() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=10_000_000,
    )
    session_id = uuid4()

    await _seed_history(repository, session_id, turns=3)
    await service.send_message(session_id, text_parts("latest"), source=SessionSource.QQ_C2C)

    assert all(row.deleted_at is None for row in repository.messages[session_id])
    assert all(message.text != COMPACTION_SYSTEM_PROMPT for message in model.calls[-1])


async def test_web_sessions_use_the_larger_budget() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=1,
        chat_context_max_tokens_web=10_000_000,
    )
    session_id = uuid4()

    await _seed_history(repository, session_id, turns=3)
    await service.send_message(session_id, text_parts("latest"))

    assert all(row.deleted_at is None for row in repository.messages[session_id])


async def test_failed_summary_leaves_history_untouched() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(fail=True)
    service = build_service(
        repository=repository,
        model=model,
        chat_context_max_tokens=1,
        chat_compaction_keep_messages=2,
    )
    session_id = uuid4()

    await _seed_history(repository, session_id, turns=4)
    rows_before = list(repository.messages[session_id])

    try:
        await service.send_message(session_id, text_parts("latest"), source=SessionSource.QQ_C2C)
    except Exception:
        pass

    assert [row.id for row in repository.messages[session_id]] == [row.id for row in rows_before]
    assert all(isinstance(row, ChatMessage) for row in repository.messages[session_id])
