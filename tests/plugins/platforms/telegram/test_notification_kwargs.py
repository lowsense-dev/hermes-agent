"""Telegram notification-mode gating (#132516): "important" mode silences ordinary sends, but a
human-decision prompt (``is_approval_prompt``) must always push — a silently delivered prompt is
indistinguishable from "no prompt" and costs the full approvals.timeout before the command is refused.
"""

import pytest

from plugins.platforms.telegram.adapter import TelegramAdapter


@pytest.mark.parametrize("mode,metadata,expected", [
    ("important", None, {"disable_notification": True}),
    ("important", {"thread_id": "t1"}, {"disable_notification": True}),
    ("important", {"notify": True}, {}),
    ("important", {"thread_id": "t1", "is_approval_prompt": True}, {}),
    ("all", None, {}),
    ("all", {"is_approval_prompt": True}, {}),
])
def test_notification_kwargs(mode, metadata, expected):
    adapter = object.__new__(TelegramAdapter)
    adapter._notifications_mode = mode
    assert adapter._notification_kwargs(metadata) == expected


def test_clarify_text_fallback_pushes_in_important_mode():
    """A failed native clarify card retries as base numbered text via adapter.send(); that
    human-decision prompt must not go out with disable_notification=True."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from gateway.config import PlatformConfig
    from gateway.run_turn_runner_clarify_delivery import text_fallback_coro

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._bot, adapter._app = MagicMock(), MagicMock()
    adapter._bot.do_api_request = AsyncMock(return_value=SimpleNamespace(message_id=1))
    adapter._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=1))
    adapter._notifications_mode = "important"

    asyncio.run(text_fallback_coro(
        adapter, chat_id="123", question="Which env?", choices=None, clarify_id="c1", session_key="s", metadata=None))

    assert adapter._bot.do_api_request.await_args.kwargs["api_kwargs"].get("disable_notification") is None

    legacy = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"rich_messages": False}))
    legacy._bot, legacy._app = MagicMock(), MagicMock()
    legacy._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=2))
    legacy._notifications_mode = "important"

    asyncio.run(text_fallback_coro(
        legacy, chat_id="123", question="Which env?", choices=None, clarify_id="c2", session_key="s", metadata=None))

    assert legacy._bot.send_message.await_args.kwargs.get("disable_notification") is None
