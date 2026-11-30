"""Dependency assembly for the DingTalk integration."""

from app.configs.settings import Settings
from app.domain.turn import TurnOptions
from app.integrations.dingtalk.connector import DingTalkStreamConnector
from app.integrations.dingtalk.handler import DingTalkMessageHandler
from app.integrations.dingtalk.sdk import build_dingtalk_connector as build_sdk_connector
from app.integrations.scopes import build_channel_service_scope, inbound_event_store_scope


def build_dingtalk_connector(settings: Settings) -> DingTalkStreamConnector:
    """Build the DingTalk connector from validated application settings."""

    assert settings.dingtalk_bot_client_id is not None
    assert settings.dingtalk_bot_client_secret is not None

    handler = DingTalkMessageHandler(
        app_timezone=settings.app_timezone,
        service_scope=build_channel_service_scope(),
        event_store_scope=inbound_event_store_scope,
        turn_options=TurnOptions(
            budget_tokens=settings.chat_context_max_tokens,
            generate_title=False,
        ),
    )
    return build_sdk_connector(
        handler,
        client_id=settings.dingtalk_bot_client_id,
        client_secret=settings.dingtalk_bot_client_secret.get_secret_value(),
    )
