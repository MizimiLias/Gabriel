"""Per-event dependency scopes shared by every inbound channel."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.configs.agent import get_chat_agent
from app.configs.database import SessionFactory
from app.integrations.channel import ServiceScope
from app.repositories.inbound_event_repository import InboundEventRepository
from app.services.chat_service import ChatService
from app.services.factory import build_chat_service


def build_channel_service_scope() -> ServiceScope:
    """Return a scope that builds one chat service per inbound event."""

    @asynccontextmanager
    async def scope() -> AsyncIterator[ChatService]:
        async with SessionFactory() as session:
            yield build_chat_service(session, agent=get_chat_agent())

    return scope


@asynccontextmanager
async def inbound_event_store_scope() -> AsyncIterator[InboundEventRepository]:
    """Create a short-lived idempotency store for one event operation."""

    async with SessionFactory() as session:
        yield InboundEventRepository(session)
