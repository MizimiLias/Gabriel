"""Channel identity for chat sessions."""

from enum import StrEnum


class SessionSource(StrEnum):
    """The channel that owns a chat session."""

    WEB = "web"
    QQ_C2C = "qq_c2c"
    QQ_GROUP = "qq_group"
    DINGTALK_C2C = "dingtalk_c2c"
    DINGTALK_GROUP = "dingtalk_group"
    DISCORD_C2C = "discord_c2c"
    DISCORD_GROUP = "discord_group"
