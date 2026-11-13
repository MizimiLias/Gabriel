"""Dependency assembly for the QQ integration."""

from app.configs.agent import get_chat_agent
from app.configs.llm import build_chat_model
from app.configs.settings import Settings
from app.integrations.qq.connector import QQBotConnector
from app.integrations.qq.handler import QQMessageHandler
from app.integrations.scopes import build_service_scope, inbound_event_store_scope


def build_qq_connector(settings: Settings) -> QQBotConnector:
    """Build the QQ connector from validated application settings."""

    if settings.qq_bot_app_id is None or settings.qq_bot_app_secret is None:
        raise ValueError("QQ bot credentials are required when QQ_BOT_ENABLED=true.")

    handler = QQMessageHandler(
        app_id=settings.qq_bot_app_id,
        app_timezone=settings.app_timezone,
        service_scope=build_service_scope(
            mcp_enabled=settings.qq_mcp_enabled,
            model_factory=build_chat_model,
            agent_factory=get_chat_agent,
        ),
        event_store_scope=inbound_event_store_scope,
    )
    return QQBotConnector(
        app_id=settings.qq_bot_app_id,
        app_secret=settings.qq_bot_app_secret.get_secret_value(),
        handler=handler,
    )
