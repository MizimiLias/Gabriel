"""Chat JSON and SSE endpoints."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Path, Query, Request, Response, status
from sse_starlette import EventSourceResponse, ServerSentEvent

from app.configs.dependencies import get_app_timezone, get_chat_service, get_request_id
from app.configs.settings import get_settings
from app.domain.session import SessionSource
from app.domain.turn import SessionBinding, TurnOptions
from app.entities.chat_message import ChatMessage, MessageRole
from app.exceptions.chat import ChatUpstreamError, PersonaNotFoundError
from app.reminders import append_runtime_reminder
from app.repositories.chat_repository import ChatSessionSummaryRow
from app.schemas.chat import (
    ChatHistoryResponse,
    ChatMessageResponse,
    ChatRequest,
    ChatResponse,
    ChatSessionListResponse,
    ChatSessionSummary,
    ChatSessionUpdateRequest,
    StreamDoneEvent,
    StreamReasoningEvent,
    StreamStartEvent,
    StreamTokenEvent,
    StreamToolCallEvent,
    StreamToolResultEvent,
)
from app.schemas.error import SSEErrorEvent
from app.services.chat_service import (
    ChatService,
    StreamDone,
    StreamReasoning,
    StreamStart,
    StreamToken,
    StreamToolCalls,
    StreamToolResult,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _message_response(message: ChatMessage) -> ChatMessageResponse:
    return ChatMessageResponse(
        id=message.id,
        role=MessageRole(message.role),
        contents=message.contents,
        created_at=message.created_at,
    )


def _session_summary(row: ChatSessionSummaryRow) -> ChatSessionSummary:
    return ChatSessionSummary(
        session_id=row.session_id,
        title=row.title,
        source=row.source,
        created_at=row.created_at,
        updated_at=row.updated_at,
        message_count=row.message_count,
        last_message_preview=row.last_message_preview,
        persona_id=row.persona_id,
        persona_name=row.persona_name,
    )


@router.post("", response_model=ChatResponse)
async def send_message(
    payload: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
    app_timezone: Annotated[str, Depends(get_app_timezone)],
) -> ChatResponse:
    """Generate one complete assistant response."""

    contents = append_runtime_reminder(payload.contents, app_timezone)
    settings = get_settings()
    reply = await service.send_message(
        payload.session_id,
        contents,
        options=TurnOptions(
            budget_tokens=settings.chat_context_max_tokens_web,
            generate_title=True,
        ),
        binding=SessionBinding(source=SessionSource.WEB),
        persona_id=payload.persona_id,
    )
    return ChatResponse(
        session_id=payload.session_id,
        title=reply.title,
        message=_message_response(reply.message),
    )


@router.post("/stream")
async def stream_message(
    request: Request,
    payload: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
    app_timezone: Annotated[str, Depends(get_app_timezone)],
) -> EventSourceResponse:
    """Generate an assistant response over Server-Sent Events."""

    request_id = get_request_id(request)
    contents = append_runtime_reminder(payload.contents, app_timezone)
    settings = get_settings()
    options = TurnOptions(
        budget_tokens=settings.chat_context_max_tokens_web,
        generate_title=True,
    )
    binding = SessionBinding(source=SessionSource.WEB)

    async def events() -> AsyncIterator[ServerSentEvent]:
        try:
            async for event in service.stream_message(
                payload.session_id,
                contents,
                options=options,
                binding=binding,
                persona_id=payload.persona_id,
            ):
                if isinstance(event, StreamStart):
                    start = StreamStartEvent(
                        session_id=event.session_id,
                        message_id=event.message_id,
                    )
                    yield ServerSentEvent(event="start", data=start.model_dump_json())
                elif isinstance(event, StreamToken):
                    yield ServerSentEvent(
                        event="token",
                        data=StreamTokenEvent(delta=event.delta).model_dump_json(),
                    )
                elif isinstance(event, StreamReasoning):
                    yield ServerSentEvent(
                        event="reasoning",
                        data=StreamReasoningEvent(delta=event.delta).model_dump_json(),
                    )
                elif isinstance(event, StreamToolCalls):
                    for call in event.calls:
                        tool_call_event = StreamToolCallEvent(
                            tool_call_id=call.id,
                            name=call.name,
                            args=call.args,
                            text=event.text or None,
                        )
                        yield ServerSentEvent(
                            event="tool_call", data=tool_call_event.model_dump_json()
                        )
                elif isinstance(event, StreamToolResult):
                    result = StreamToolResultEvent(
                        tool_call_id=event.tool_call_id,
                        name=event.name,
                        content=event.content,
                        is_error=event.is_error,
                    )
                    yield ServerSentEvent(event="tool_result", data=result.model_dump_json())
                elif isinstance(event, StreamDone):
                    done = StreamDoneEvent(
                        session_id=event.session_id,
                        message_id=event.message_id,
                        title=event.title,
                        created_at=event.created_at,
                    )
                    yield ServerSentEvent(event="done", data=done.model_dump_json())
        except asyncio.CancelledError:
            raise
        except PersonaNotFoundError:
            error = SSEErrorEvent(
                code="PERSONA_NOT_FOUND",
                message="The requested persona does not exist.",
                request_id=request_id,
            )
            yield ServerSentEvent(event="error", data=error.model_dump_json())
        except ChatUpstreamError as exc:
            error = SSEErrorEvent(
                code="LLM_UPSTREAM_ERROR",
                message=str(exc),
                request_id=request_id,
            )
            yield ServerSentEvent(event="error", data=error.model_dump_json())
        except Exception:
            logger.exception(
                "chat_stream_failed",
                request_id=request_id,
                session_id=str(payload.session_id),
            )
            error = SSEErrorEvent(
                code="INTERNAL_ERROR",
                message="An unexpected error occurred while streaming the response.",
                request_id=request_id,
            )
            yield ServerSentEvent(event="error", data=error.model_dump_json())

    return EventSourceResponse(
        events(),
        ping=15,
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/sessions", response_model=ChatSessionListResponse)
async def list_sessions(
    service: Annotated[ChatService, Depends(get_chat_service)],
    source: Annotated[SessionSource, Query()] = SessionSource.WEB,
) -> ChatSessionListResponse:
    """Return sessions for one source ordered by recent activity."""

    sessions = await service.list_sessions(source)
    return ChatSessionListResponse(items=[_session_summary(row) for row in sessions])


@router.get("/sessions/{session_id}/messages", response_model=ChatHistoryResponse)
async def get_history(
    session_id: Annotated[uuid.UUID, Path()],
    service: Annotated[ChatService, Depends(get_chat_service)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ChatHistoryResponse:
    """Return recent messages for one session."""

    title, messages = await service.get_history(session_id, limit)
    return ChatHistoryResponse(
        session_id=session_id,
        title=title,
        messages=[_message_response(message) for message in messages],
    )


@router.patch("/sessions/{session_id}", response_model=ChatSessionSummary)
async def rename_session(
    session_id: Annotated[uuid.UUID, Path()],
    payload: ChatSessionUpdateRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatSessionSummary:
    """Rename an existing session."""

    updated = await service.rename_session(session_id, payload.title)
    return _session_summary(updated)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: Annotated[uuid.UUID, Path()],
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> Response:
    """Delete a session and its messages."""

    await service.delete_session(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
