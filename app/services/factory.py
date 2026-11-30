"""Shared assembly of a request- or event-scoped chat service."""

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.runtime import ChatAgent
from app.configs.llm import build_chat_model
from app.configs.settings import get_settings
from app.repositories.chat_repository import ChatRepository
from app.repositories.persona_repository import PersonaRepository
from app.services.chat_service import ChatService


def build_chat_service(
    session: AsyncSession,
    *,
    agent: ChatAgent | None,
) -> ChatService:
    """Build a chat service over one database session."""

    return ChatService(
        ChatRepository(session),
        build_chat_model(),
        get_settings(),
        PersonaRepository(session),
        agent=agent,
    )
