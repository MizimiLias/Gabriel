"""Chat service memory, title, and persistence tests."""

from datetime import UTC, datetime
from typing import Any, cast
from uuid import uuid4

import pytest

from app.domain.content import (
    ImageURL,
    ImageURLPart,
    TextPart,
    parse_stored_parts,
    plain_text_from_parts,
)
from app.domain.session import SessionSource
from app.entities.chat_message import ChatMessage, MessageKind
from app.exceptions.chat import ChatUpstreamError, PersonaNotFoundError
from app.prompts import TITLE_SYSTEM_PROMPT
from app.repositories.chat_repository import ChatRepository, StoredHeaderMessage
from app.repositories.persona_repository import (
    PersonaMessageDraft,
    PersonaMessageMutation,
    PersonaRecord,
    PersonaRepository,
)
from app.services.chat_service import ChatService, StreamDone, StreamStart, StreamToken
from tests.support import (
    ChatServiceAdapter,
    FakeChatModel,
    FakeChatRepository,
    FakePersonaRepository,
    make_settings,
    text_parts,
    visible_message_text,
)

_TOOL_CALL_PARTS = {
    "type": "tool_call",
    "id": "call-1",
    "name": "search",
    "args": {"query": "weather"},
}


def _image_part(url: str) -> ImageURLPart:
    return ImageURLPart(image_url=ImageURL(url=url))


def build_service(
    *,
    repository: FakeChatRepository,
    model: FakeChatModel,
    persona_repository: FakePersonaRepository | None = None,
    **setting_overrides: object,
) -> Any:
    persona_kwargs = (
        {}
        if persona_repository is None
        else {"persona_repository": cast(PersonaRepository, persona_repository)}
    )
    settings = make_settings(**setting_overrides)
    service = ChatService(
        cast(ChatRepository, repository),
        model.as_base_chat_model(),
        settings,
        **persona_kwargs,
    )
    return ChatServiceAdapter(service, settings)


async def test_second_turn_receives_persisted_history() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(response="first answer")
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("My name is Ada"))
    model.response = "Your name is Ada"
    await service.send_message(session_id, text_parts("What is my name?"))

    serialized = [(message.type, visible_message_text(message)) for message in model.last_messages]
    assert serialized == [
        ("human", "My name is Ada"),
        ("ai", "first answer"),
        ("human", "What is my name?"),
    ]


async def test_contents_are_persisted_verbatim() -> None:
    """The service no longer assembles reminders; it stores exactly what it receives."""

    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"))

    stored_parts = repository.saved_exchanges[0][1]
    assert stored_parts == [{"type": "text", "text": "hello"}]
    assert repository.messages[session_id][0].contents == stored_parts

    human_message = model.calls[0][-1]
    assert human_message.content == [{"type": "text", "text": "hello"}]


async def test_caller_enriched_contents_reach_model_and_storage() -> None:
    """An adapter-assembled reminder is passed through untouched."""

    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()
    reminder = TextPart(text="<system_reminder>Sender: Alice (openid: member-1)</system_reminder>")
    enriched = [*text_parts("hello"), reminder]

    await service.send_message(session_id, enriched, source=SessionSource.QQ_GROUP)

    stored_parts = repository.saved_exchanges[0][1]
    assert len(stored_parts) == 2
    assert stored_parts[0] == {"type": "text", "text": "hello"}
    assert stored_parts[1] == reminder.model_dump(mode="json")
    assert plain_text_from_parts(parse_stored_parts(stored_parts)) == "hello"

    human_message = model.calls[0][-1]
    assert isinstance(human_message.content, list)
    assert human_message.content[-1]["text"] == reminder.text


async def test_stream_persists_caller_enriched_contents_verbatim() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()
    reminder = TextPart(text="<system_reminder>Current datetime: test</system_reminder>")
    enriched = [*text_parts("hello"), reminder]

    _ = [
        event
        async for event in service.stream_message(
            session_id, enriched, source=SessionSource.QQ_GROUP
        )
    ]

    stored_parts = repository.saved_exchanges[0][1]
    assert len(stored_parts) == 2
    assert stored_parts[-1] == reminder.model_dump(mode="json")


async def test_image_part_reaches_model_and_is_persisted() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()
    image = _image_part("https://example.com/image.png")

    await service.send_message(session_id, [*text_parts("describe this"), image])

    human_message = model.calls[0][0]
    assert isinstance(human_message.content, list)
    assert human_message.content[1] == image.model_dump(mode="json")
    assert repository.saved_exchanges[0][1][1] == image.model_dump(mode="json")


async def test_full_history_is_replayed() -> None:
    """History is no longer truncated by a row-count window."""

    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("one"))
    await service.send_message(session_id, text_parts("two"))
    await service.send_message(session_id, text_parts("three"))

    assert [visible_message_text(message) for message in model.last_messages] == [
        "one",
        model.response,
        "two",
        model.response,
        "three",
    ]


async def test_session_without_persona_sends_no_system_message() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"), source=SessionSource.QQ_C2C)

    assert [message.type for message in model.last_messages] == ["human"]


async def test_first_exchange_generates_title_once() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(title_response="Ada's name")
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    reply = await service.send_message(session_id, text_parts("My name is Ada"))
    assert reply.title == "Ada's name"
    assert repository.titles[session_id] == "Ada's name"

    model.title_response = "A different title"
    await service.send_message(session_id, text_parts("What is my name?"))
    assert repository.titles[session_id] == "Ada's name"


async def test_title_generation_failure_uses_first_message() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(fail_title=True)
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    reply = await service.send_message(session_id, text_parts("  Plan a quiet weekend  "))
    assert reply.title == "Plan a quiet weekend"
    assert len(repository.messages[session_id]) == 2


@pytest.mark.parametrize("source", [SessionSource.QQ_C2C, SessionSource.QQ_GROUP])
async def test_non_web_source_skips_title_generation(source: SessionSource) -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    reply = await service.send_message(session_id, text_parts("hello"), source=source)

    assert reply.title is None
    assert repository.titles[session_id] is None
    assert model.title_calls == 0


@pytest.mark.parametrize("source", [SessionSource.QQ_C2C, SessionSource.QQ_GROUP])
async def test_non_web_stream_skips_title_generation(source: SessionSource) -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    events = [
        event async for event in service.stream_message(session_id, text_parts("Hi"), source=source)
    ]

    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.title is None
    assert repository.titles[session_id] is None
    assert model.title_calls == 0


async def test_stream_persists_only_after_completion() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(chunks=["Hello", " world"])
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    events = [event async for event in service.stream_message(session_id, text_parts("Hi"))]

    assert isinstance(events[0], StreamStart)
    assert [event.delta for event in events if isinstance(event, StreamToken)] == [
        "Hello",
        " world",
    ]
    assert isinstance(events[-1], StreamDone)
    assert events[-1].title == "Test conversation"
    assert len(repository.messages[session_id]) == 2


async def test_stream_failure_does_not_persist() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(fail=True)
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    with pytest.raises(Exception, match="could not complete"):
        _ = [event async for event in service.stream_message(session_id, text_parts("Hi"))]

    assert session_id not in repository.messages


async def test_external_session_identity_is_persisted() -> None:
    repository = FakeChatRepository()
    service = build_service(repository=repository, model=FakeChatModel())
    session_id = uuid4()

    await service.send_message(
        session_id,
        text_parts("hello"),
        source=SessionSource.QQ_C2C,
        external_key="app:user",
    )

    assert repository.sources[session_id] == SessionSource.QQ_C2C
    assert repository.external_keys[session_id] == "app:user"
    assert repository.titles[session_id] is None


def _persona_messages() -> list[PersonaMessageDraft]:
    return [
        PersonaMessageDraft(role="user", content="Who are you?"),
        PersonaMessageDraft(role="assistant", content="I am Ada."),
    ]


async def _create_persona(
    personas: FakePersonaRepository,
    *,
    name: str = "Ada",
    system_prompt: str = "You are Ada.",
) -> PersonaRecord:
    return await personas.create(
        name=name,
        description=None,
        system_prompt=system_prompt,
        messages=_persona_messages(),
    )


async def test_first_web_message_injects_persona() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel()
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"), persona_id=persona.persona_id)

    assert [(message.type, visible_message_text(message)) for message in model.calls[0]] == [
        ("system", "You are Ada."),
        ("human", "Who are you?"),
        ("ai", "I am Ada."),
        ("human", "hello"),
    ]
    assert repository.persona_ids[session_id] == persona.persona_id


async def test_first_web_message_without_persona_has_no_system_message() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(
        repository=repository, model=model, persona_repository=FakePersonaRepository()
    )
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"))

    assert [(message.type, visible_message_text(message)) for message in model.calls[0]] == [
        ("human", "hello")
    ]
    assert repository.persona_ids[session_id] is None


async def test_existing_session_keeps_its_persona_and_ignores_requested_id() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    first = await _create_persona(personas, name="Ada", system_prompt="You are Ada.")
    second = await _create_persona(personas, name="Bob", system_prompt="You are Bob.")
    model = FakeChatModel()
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("first"), persona_id=first.persona_id)
    await service.send_message(session_id, text_parts("second"), persona_id=second.persona_id)

    assert visible_message_text(model.calls[-1][0]) == "You are Ada."
    assert repository.persona_ids[session_id] == first.persona_id


async def test_existing_session_without_persona_ignores_requested_id() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel()
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("first"))
    await service.send_message(session_id, text_parts("second"), persona_id=persona.persona_id)

    assert model.calls[-1][0].type == "human"
    assert repository.persona_ids[session_id] is None


async def test_qq_session_with_database_persona_is_injected() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel()
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    await repository.save_exchange(
        session_id=session_id,
        user_contents=[{"type": "text", "text": "earlier"}],
        assistant_contents=[{"type": "text", "text": "answer"}],
        assistant_message_id=uuid4(),
        source=SessionSource.QQ_GROUP,
        external_key="app:group",
        persona_id=persona.persona_id,
    )

    await service.send_message(session_id, text_parts("hello"), source=SessionSource.QQ_GROUP)

    # The earlier exchange was written without a header, so history starts at user.
    assert [message.type for message in model.calls[-1]] == ["human", "ai", "human"]


async def test_qq_session_without_persona_has_no_system_message() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(
        repository=repository, model=model, persona_repository=FakePersonaRepository()
    )
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"), source=SessionSource.QQ_C2C)

    assert model.calls[-1][0].type == "human"


async def test_persona_edits_do_not_change_an_existing_session() -> None:
    """A persona is frozen into history when the session is created."""

    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel()
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("first"), persona_id=persona.persona_id)
    await personas.update_with_messages(
        persona.persona_id,
        name=persona.name,
        description=None,
        system_prompt="You are Ada, briefly.",
        messages=[
            PersonaMessageMutation(
                id=message.id,
                role=message.role,
                content=message.content,
            )
            for message in persona.messages
        ],
    )
    await service.send_message(session_id, text_parts("second"))

    assert visible_message_text(model.calls[-1][0]) == "You are Ada."


async def test_deleting_a_persona_keeps_the_existing_session_header() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel()
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("first"), persona_id=persona.persona_id)
    await personas.delete(persona.persona_id)
    await service.send_message(session_id, text_parts("second"))

    assert visible_message_text(model.calls[-1][0]) == "You are Ada."


async def test_unknown_persona_on_first_message_raises() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    service = build_service(
        repository=repository, model=FakeChatModel(), persona_repository=personas
    )

    with pytest.raises(PersonaNotFoundError):
        await service.send_message(uuid4(), text_parts("hello"), persona_id=uuid4())


async def test_stream_injects_persona_and_persists_only_the_exchange() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel(chunks=["Hi", " there"])
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    events = [
        event
        async for event in service.stream_message(
            session_id,
            text_parts("hello"),
            source=SessionSource.QQ_C2C,
            persona_id=persona.persona_id,
        )
    ]

    assert isinstance(events[-1], StreamDone)
    assert [(message.type, visible_message_text(message)) for message in model.calls[0]] == [
        ("system", "You are Ada."),
        ("human", "Who are you?"),
        ("ai", "I am Ada."),
        ("human", "hello"),
    ]
    assert repository.persona_ids[session_id] == persona.persona_id
    # The persona header and the exchange: 3 header rows + user + assistant.
    assert len(repository.messages[session_id]) == 5


async def test_preset_dialogue_is_replayed_from_history_on_later_turns() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel(response="answer")
    service = build_service(
        repository=repository,
        model=model,
        persona_repository=personas,
    )
    session_id = uuid4()

    await service.send_message(
        session_id, text_parts("one"), source=SessionSource.QQ_C2C, persona_id=persona.persona_id
    )
    await service.send_message(session_id, text_parts("two"), source=SessionSource.QQ_C2C)

    chat_call = model.calls[-1]
    assert [visible_message_text(message) for message in chat_call] == [
        "You are Ada.",
        "Who are you?",
        "I am Ada.",
        "one",
        "answer",
        "two",
    ]


async def test_title_generation_excludes_persona_presets() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    model = FakeChatModel(title_response="Greeting")
    service = build_service(repository=repository, model=model, persona_repository=personas)
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"), persona_id=persona.persona_id)

    title_call = model.calls[1]
    assert visible_message_text(title_call[0]) == TITLE_SYSTEM_PROMPT
    assert all("Who are you?" not in visible_message_text(message) for message in title_call)


async def test_first_message_persists_the_persona_header_into_history() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    service = build_service(
        repository=repository, model=FakeChatModel(), persona_repository=personas
    )
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"), persona_id=persona.persona_id)

    stored = repository.messages[session_id]
    assert [(message.role, message.kind) for message in stored] == [
        ("system", "persona"),
        ("user", "persona"),
        ("assistant", "persona"),
        ("user", "dialogue"),
        ("assistant", "dialogue"),
    ]
    assert [
        plain_text_from_parts(parse_stored_parts(message.contents)) for message in stored[:3]
    ] == [
        "You are Ada.",
        "Who are you?",
        "I am Ada.",
    ]


async def test_persona_header_is_written_only_once() -> None:
    repository = FakeChatRepository()
    personas = FakePersonaRepository()
    persona = await _create_persona(personas)
    service = build_service(
        repository=repository, model=FakeChatModel(), persona_repository=personas
    )
    session_id = uuid4()

    await service.send_message(session_id, text_parts("first"), persona_id=persona.persona_id)
    await service.send_message(session_id, text_parts("second"), persona_id=persona.persona_id)

    stored = repository.messages[session_id]
    assert sum(1 for message in stored if message.kind == "persona") == 3


async def test_session_without_persona_persists_no_header() -> None:
    repository = FakeChatRepository()
    service = build_service(
        repository=repository, model=FakeChatModel(), persona_repository=FakePersonaRepository()
    )
    session_id = uuid4()

    await service.send_message(session_id, text_parts("hello"))

    assert [message.kind for message in repository.messages[session_id]] == [
        "dialogue",
        "dialogue",
    ]


async def test_summary_row_survives_trimming_from_a_persona_only_header() -> None:
    """A system-only persona header must not let trimming drop a later summary row."""

    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()
    now = datetime.now(UTC)

    repository.messages[session_id] = [
        ChatMessage(
            id=uuid4(),
            session_id=session_id,
            role="system",
            kind=MessageKind.PERSONA.value,
            contents=[{"type": "text", "text": "You are Ada."}],
            sequence=1,
            token_count=0,
            created_at=now,
        ),
        ChatMessage(
            id=uuid4(),
            session_id=session_id,
            role="system",
            kind=MessageKind.SUMMARY.value,
            contents=[
                {"type": "text", "text": "<conversation_summary>old talk</conversation_summary>"}
            ],
            sequence=10,
            token_count=0,
            created_at=now,
        ),
        ChatMessage(
            id=uuid4(),
            session_id=session_id,
            role="assistant",
            kind=MessageKind.DIALOGUE.value,
            contents=[_TOOL_CALL_PARTS],
            sequence=11,
            token_count=0,
            created_at=now,
        ),
        ChatMessage(
            id=uuid4(),
            session_id=session_id,
            role="user",
            kind=MessageKind.DIALOGUE.value,
            contents=text_parts("next question"),
            sequence=12,
            token_count=0,
            created_at=now,
        ),
    ]

    await service.send_message(session_id, text_parts("hello"))

    chat_call = next(call for call in model.calls if call[0].text != TITLE_SYSTEM_PROMPT)
    rendered = [message.type for message in chat_call]
    texts = [visible_message_text(message) for message in chat_call]
    assert rendered == ["system", "system", "human", "human"]
    assert texts[0] == "You are Ada."
    assert "old talk" in texts[1]


async def test_stored_system_row_is_replayed_as_a_system_message() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel()
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    await repository.save_exchange(
        session_id=session_id,
        user_contents=[{"type": "text", "text": "earlier"}],
        assistant_contents=[{"type": "text", "text": "answer"}],
        assistant_message_id=uuid4(),
        header_messages=[
            StoredHeaderMessage(role="system", contents=[{"type": "text", "text": "You are Ada."}])
        ],
        source=SessionSource.QQ_C2C,
        external_key="app:user",
    )

    await service.send_message(session_id, text_parts("hello"), source=SessionSource.QQ_C2C)

    assert [(message.type, visible_message_text(message)) for message in model.last_messages] == [
        ("system", "You are Ada."),
        ("human", "earlier"),
        ("ai", "answer"),
        ("human", "hello"),
    ]


async def test_long_assistant_response_is_persisted() -> None:
    repository = FakeChatRepository()
    response = "x" * 40_000
    model = FakeChatModel(response=response)
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    reply = await service.send_message(session_id, text_parts("hi"))

    assert reply.message.contents == [{"type": "text", "text": response}]


async def test_whitespace_only_assistant_response_is_rejected() -> None:
    repository = FakeChatRepository()
    model = FakeChatModel(response="   \n")
    service = build_service(repository=repository, model=model)
    session_id = uuid4()

    with pytest.raises(ChatUpstreamError, match="empty response"):
        await service.send_message(session_id, text_parts("hi"))

    assert session_id not in repository.messages
