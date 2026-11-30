"""FastAPI dependency providers."""

from collections.abc import AsyncIterator

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.configs.agent import get_chat_agent
from app.configs.database import SessionFactory
from app.configs.settings import get_settings
from app.repositories.persona_repository import PersonaRepository
from app.services.chat_service import ChatService
from app.services.factory import build_chat_service
from app.services.persona_service import PersonaService


async def get_db() -> AsyncIterator[AsyncSession]:
    """Yield one database session per request."""

    async with SessionFactory() as session:
        yield session


def get_request_id(request: Request) -> str:
    """Return the request ID assigned by middleware."""

    return getattr(request.state, "request_id", "unknown")


def get_app_timezone() -> str:
    """Return the configured IANA timezone used for runtime reminders."""

    return get_settings().app_timezone


async def get_chat_service(
    db: AsyncSession = Depends(get_db),  # noqa: B008
) -> ChatService:
    """Assemble the request-scoped chat service."""

    return build_chat_service(db, agent=get_chat_agent())


async def get_persona_service(
    db: AsyncSession = Depends(get_db),  # noqa: B008
) -> PersonaService:
    """Assemble the request-scoped persona service."""

    return PersonaService(PersonaRepository(db))
