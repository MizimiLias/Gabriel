"""Per-event dependency scopes shared by every inbound channel.

Each inbound message gets its own database session and, depending on the channel's
MCP policy, either the shared tool-calling agent or a bare chat model.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from langchain_core.language_models import BaseChatModel

from app.agents.runtime import ChatAgent
from app.configs.agent import get_chat_agent
from app.configs.database import SessionFactory
from app.configs.llm import build_chat_model
from app.configs.settings import get_settings
from app.integrations.channel import ServiceScope
from app.repositories.chat_repository import ChatRepository, InboundEventRepository
from app.repositories.persona_repository import PersonaRepository
from app.services.chat_service import ChatService

type ModelFactory = Callable[[], BaseChatModel]
type AgentFactory = Callable[[], ChatAgent | None]


def build_service_scope(
    *,
    mcp_enabled: bool,
    model_factory: ModelFactory = build_chat_model,
    agent_factory: AgentFactory,
) -> ServiceScope:
    """Return a scope factory for one channel's chat service."""

    @asynccontextmanager
    async def scope() -> AsyncIterator[ChatService]:
        settings = get_settings()
        agent = agent_factory() if mcp_enabled else None
        async with SessionFactory() as session:
            yield ChatService(
                ChatRepository(session),
                model_factory(),
                settings,
                PersonaRepository(session),
                agent=agent,
            )

    return scope


def build_channel_service_scope(*, mcp_enabled: bool) -> ServiceScope:
    """Build one channel's chat service using the standard model and agent wiring."""

    return build_service_scope(mcp_enabled=mcp_enabled, agent_factory=get_chat_agent)


@asynccontextmanager
async def inbound_event_store_scope() -> AsyncIterator[InboundEventRepository]:
    """Create a short-lived idempotency store for one event operation."""

    async with SessionFactory() as session:
        yield InboundEventRepository(session)
