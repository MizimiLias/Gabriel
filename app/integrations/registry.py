"""Build the enabled set of inbound connectors.

SDK imports are deliberately inside the enable check so a disabled integration costs
no import time and no memory in the running process.
"""

from app.configs.settings import Settings
from app.connectors.base import Connector
from app.connectors.manager import ConnectorManager


def build_connector_manager(settings: Settings) -> ConnectorManager:
    """Assemble connectors enabled by runtime configuration."""

    connectors: list[Connector] = []
    if settings.qq_bot_enabled:
        from app.integrations.qq.factory import build_qq_connector

        connectors.append(build_qq_connector(settings))
    if settings.dingtalk_bot_enabled:
        from app.integrations.dingtalk.factory import build_dingtalk_connector

        connectors.append(build_dingtalk_connector(settings))
    if settings.discord_bot_enabled:
        from app.integrations.discord.factory import build_discord_connector

        connectors.append(build_discord_connector(settings))
    return ConnectorManager(connectors)
