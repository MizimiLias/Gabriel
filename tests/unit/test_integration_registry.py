"""Registry lazy-import and connector enable/disable tests."""

import json
import os
import subprocess
import sys
from pathlib import Path

from app.configs.settings import Settings
from app.integrations.registry import build_connector_manager

REPO_ROOT = Path(__file__).parents[2]


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "db_password": "test-password",
        "chat_base_url": "https://example.invalid/v1",
        "chat_api_key": "test-key",
        "chat_model": "test-model",
        "qq_bot_enabled": False,
        "dingtalk_bot_enabled": False,
        "discord_bot_enabled": False,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def _imported_modules(env_overrides: dict[str, str], *, build: bool = False) -> set[str]:
    body = (
        "from app.configs.settings import get_settings;"
        "from app.integrations.registry import build_connector_manager;"
        "build_connector_manager(get_settings());"
        if build
        else "import app.main;"
    )
    script = f"import json, sys;{body}print(json.dumps(sorted(sys.modules)))"
    environment = {
        **os.environ,
        "MPLBACKEND": "Agg",
        **env_overrides,
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return set(json.loads(result.stdout.strip().splitlines()[-1]))


def test_disabled_integrations_load_no_sdk() -> None:
    modules = _imported_modules(
        {
            "QQ_BOT_ENABLED": "false",
            "DINGTALK_BOT_ENABLED": "false",
            "DISCORD_BOT_ENABLED": "false",
            "DB_PASSWORD": "test-password",
            "CHAT_BASE_URL": "https://example.invalid/v1",
            "CHAT_API_KEY": "test-key",
            "CHAT_MODEL": "test-model",
        }
    )

    assert "botpy" not in modules
    assert "dingtalk_stream" not in modules
    assert "discord" not in modules


def test_enabling_qq_imports_its_sdk_when_connectors_are_built() -> None:
    modules = _imported_modules(
        {
            "QQ_BOT_ENABLED": "true",
            "QQ_BOT_APP_ID": "app",
            "QQ_BOT_APP_SECRET": "secret",
            "DINGTALK_BOT_ENABLED": "false",
            "DISCORD_BOT_ENABLED": "false",
            "DB_PASSWORD": "test-password",
            "CHAT_BASE_URL": "https://example.invalid/v1",
            "CHAT_API_KEY": "test-key",
            "CHAT_MODEL": "test-model",
        },
        build=True,
    )

    assert "botpy" in modules
    assert "discord" not in modules


def test_enabling_dingtalk_does_not_import_the_sdk_until_it_connects() -> None:
    """The DingTalk SDK is loaded by the client factory, not by building the connector."""

    modules = _imported_modules(
        {
            "QQ_BOT_ENABLED": "false",
            "DINGTALK_BOT_ENABLED": "true",
            "DINGTALK_BOT_CLIENT_ID": "client-id",
            "DINGTALK_BOT_CLIENT_SECRET": "client-secret",
            "DISCORD_BOT_ENABLED": "false",
            "DB_PASSWORD": "test-password",
            "CHAT_BASE_URL": "https://example.invalid/v1",
            "CHAT_API_KEY": "test-key",
            "CHAT_MODEL": "test-model",
        },
        build=True,
    )

    assert "dingtalk_stream" not in modules
    assert "botpy" not in modules
    assert "discord" not in modules


def test_enabling_discord_imports_its_sdk_when_connectors_are_built() -> None:
    modules = _imported_modules(
        {
            "QQ_BOT_ENABLED": "false",
            "DINGTALK_BOT_ENABLED": "false",
            "DISCORD_BOT_ENABLED": "true",
            "DISCORD_BOT_TOKEN": "token",
            "DB_PASSWORD": "test-password",
            "CHAT_BASE_URL": "https://example.invalid/v1",
            "CHAT_API_KEY": "test-key",
            "CHAT_MODEL": "test-model",
        },
        build=True,
    )

    assert "discord" in modules
    assert "botpy" not in modules
    assert "dingtalk_stream" not in modules


def test_manager_has_no_connectors_when_everything_is_disabled() -> None:
    manager = build_connector_manager(_settings())

    assert manager._connectors == []
