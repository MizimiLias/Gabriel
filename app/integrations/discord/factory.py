"""Dependency assembly for the Discord integration."""

from app.configs.settings import Settings
from app.domain.turn import TurnOptions
from app.integrations.discord.connector import DiscordBotConnector
from app.integrations.discord.handler import DiscordMessageHandler
from app.integrations.scopes import build_channel_service_scope, inbound_event_store_scope


def build_discord_connector(settings: Settings) -> DiscordBotConnector:
    """Build the Discord connector from validated application settings."""

    token = settings.discord_bot_token
    assert token is not None

    handler = DiscordMessageHandler(
        app_timezone=settings.app_timezone,
        service_scope=build_channel_service_scope(),
        event_store_scope=inbound_event_store_scope,
        turn_options=TurnOptions(
            budget_tokens=settings.chat_context_max_tokens,
            generate_title=False,
        ),
    )
    return DiscordBotConnector(
        token=token.get_secret_value(),
        proxy=settings.discord_bot_proxy,
        handler=handler,
    )
