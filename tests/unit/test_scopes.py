"""Shared per-channel service scope assembly tests."""

from typing import Any

from app.integrations import scopes


def test_build_channel_service_scope_wires_the_standard_agent(monkeypatch: Any) -> None:
    calls: dict[str, object] = {}

    def fake_build_service_scope(**kwargs: object) -> object:
        calls.update(kwargs)
        return "scope"

    def fake_agent_factory() -> None:
        return None

    monkeypatch.setattr(scopes, "build_service_scope", fake_build_service_scope)
    monkeypatch.setattr(scopes, "get_chat_agent", fake_agent_factory)

    result = scopes.build_channel_service_scope(mcp_enabled=True)

    assert result == "scope"
    assert calls["mcp_enabled"] is True
    assert calls["agent_factory"] is fake_agent_factory
