"""Shared per-channel service scope assembly tests."""

from contextlib import asynccontextmanager
from typing import Any

from app.integrations import scopes


@asynccontextmanager
async def _fake_session() -> Any:
    yield object()


async def test_build_channel_service_scope_uses_the_global_agent(monkeypatch: Any) -> None:
    calls: dict[str, object] = {}

    def fake_build_chat_service(session: object, *, agent: object) -> object:
        calls["session"] = session
        calls["agent"] = agent
        return "service"

    def fake_agent() -> str:
        return "agent-sentinel"

    monkeypatch.setattr(scopes, "SessionFactory", _fake_session)
    monkeypatch.setattr(scopes, "build_chat_service", fake_build_chat_service)
    monkeypatch.setattr(scopes, "get_chat_agent", fake_agent)

    scope = scopes.build_channel_service_scope()
    async with scope() as service:
        assert service == "service"

    assert calls["agent"] == "agent-sentinel"
