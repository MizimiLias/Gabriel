"""Dependency assembly for the Discord integration."""

from app.configs.settings import Settings
from app.integrations.discord.connector import DiscordBotConnector
from app.integrations.discord.handler import DiscordMessageHandler
from app.integrations.scopes import build_channel_service_scope, inbound_event_store_scope


def build_discord_connector(settings: Settings) -> DiscordBotConnector:
    """Build the Discord connector from validated application settings."""

    token = settings.discord_bot_token
    if token is None or not token.get_secret_value().strip():
        raise ValueError("DISCORD_BOT_TOKEN is required when DISCORD_BOT_ENABLED=true.")

    handler = DiscordMessageHandler(
        app_timezone=settings.app_timezone,
        service_scope=build_channel_service_scope(
            mcp_enabled=settings.discord_mcp_enabled,
        ),
        event_store_scope=inbound_event_store_scope,
    )
    return DiscordBotConnector(
        token=token.get_secret_value(),
        proxy=settings.discord_bot_proxy,
        handler=handler,
    )
