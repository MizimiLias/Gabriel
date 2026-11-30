"""Dependency assembly for the QQ integration."""

from app.configs.settings import Settings
from app.domain.turn import TurnOptions
from app.integrations.qq.connector import QQBotConnector
from app.integrations.qq.handler import QQMessageHandler
from app.integrations.scopes import build_channel_service_scope, inbound_event_store_scope


def build_qq_connector(settings: Settings) -> QQBotConnector:
    """Build the QQ connector from validated application settings."""

    assert settings.qq_bot_app_id is not None
    assert settings.qq_bot_app_secret is not None

    handler = QQMessageHandler(
        app_id=settings.qq_bot_app_id,
        app_timezone=settings.app_timezone,
        service_scope=build_channel_service_scope(),
        event_store_scope=inbound_event_store_scope,
        turn_options=TurnOptions(
            budget_tokens=settings.chat_context_max_tokens,
            generate_title=False,
        ),
    )
    return QQBotConnector(
        app_id=settings.qq_bot_app_id,
        app_secret=settings.qq_bot_app_secret.get_secret_value(),
        handler=handler,
    )
