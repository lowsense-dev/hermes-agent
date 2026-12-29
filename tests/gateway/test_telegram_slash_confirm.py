"""Regression guard: send_slash_confirm must use format_message + MARKDOWN_V2."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)
from plugins.platforms.telegram.adapter import TelegramAdapter
from gateway.config import PlatformConfig


def _make_adapter(extra=None):
    config = PlatformConfig(enabled=True, token="test-token", extra=extra or {})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._bot.do_api_request = AsyncMock(return_value=SimpleNamespace(message_id=7))
    adapter._app = MagicMock()
    return adapter


class TestSendSlashConfirm:

    @pytest.mark.asyncio
    async def test_uses_rich_messages_by_default(self):
        """By default send_slash_confirm sends cleanly formatted Rich Markdown via sendRichMessage."""
        adapter = _make_adapter()
        result = await adapter.send_slash_confirm(
            chat_id="100",
            title="Confirm",
            message="/run script_name.sh --flag=value [option]",
            session_key="sk",
            confirm_id="cid1",
        )
        assert result.success is True
        call = adapter._bot.do_api_request.call_args
        assert call.args[0] == "sendRichMessage"
        api_kwargs = call.kwargs["api_kwargs"]
        assert "**Confirm**" in api_kwargs["rich_message"]["markdown"]
        assert "/run script_name.sh --flag=value [option]" in api_kwargs["rich_message"]["markdown"]
        assert api_kwargs["reply_markup"] is not None

    @pytest.mark.asyncio
    async def test_uses_markdown_v2_and_escapes_special_chars(self):
        """When rich_messages is disabled, send_slash_confirm falls back to format_message + MARKDOWN_V2."""
        adapter = _make_adapter(extra={"rich_messages": False})
        sent = {}

        async def mock_send(**kwargs):
            sent.update(kwargs)
            return SimpleNamespace(message_id=7)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send)

        result = await adapter.send_slash_confirm(
            chat_id="100",
            title="Confirm",
            message="/run script_name.sh --flag=value [option]",
            session_key="sk",
            confirm_id="cid1",
        )

        assert result.success is True
        assert "MARKDOWN_V2" in repr(sent["parse_mode"])
        # Underscores and dots must be escaped by format_message
        assert "script\\_name" in sent["text"]
        assert "\\." in sent["text"]


