"""Dependency assembly for the DingTalk integration."""

from app.configs.agent import get_chat_agent
from app.configs.llm import build_chat_model
from app.configs.settings import Settings
from app.integrations.dingtalk.connector import DingTalkStreamConnector
from app.integrations.dingtalk.handler import DingTalkMessageHandler
from app.integrations.dingtalk.sdk import build_dingtalk_connector as build_sdk_connector
from app.integrations.scopes import build_service_scope, inbound_event_store_scope


def build_dingtalk_connector(settings: Settings) -> DingTalkStreamConnector:
    """Build the DingTalk connector from validated application settings."""

    if settings.dingtalk_bot_client_id is None or settings.dingtalk_bot_client_secret is None:
        raise ValueError("DingTalk credentials are required when DINGTALK_BOT_ENABLED=true.")

    handler = DingTalkMessageHandler(
        app_timezone=settings.app_timezone,
        service_scope=build_service_scope(
            mcp_enabled=settings.dingtalk_mcp_enabled,
            model_factory=build_chat_model,
            agent_factory=get_chat_agent,
        ),
        event_store_scope=inbound_event_store_scope,
    )
    return build_sdk_connector(
        handler,
        client_id=settings.dingtalk_bot_client_id,
        client_secret=settings.dingtalk_bot_client_secret.get_secret_value(),
    )
