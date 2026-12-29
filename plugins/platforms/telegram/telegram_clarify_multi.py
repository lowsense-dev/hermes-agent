"""Multi-select clarify on Telegram: toggle buttons, then Send.

A ``multi_select`` clarify renders one ``cl:<id>:t<idx>`` toggle per choice plus "Other" and
"Send" (``cl:<id>:go``). A toggle only flips the checkmark; Send resolves the entry once with a
JSON array of the checked labels, the same shape the typed ``"1, 3"`` reply resolves to, so the
tool reports each pick as its own answer.
"""

from __future__ import annotations

import html
import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def pending_multi_entry(clarify_id: str) -> Optional[Any]:
    """The pending entry when it is a multi-select with choices, else None."""
    from tools.clarify_gateway import get_pending
    entry = get_pending(clarify_id)
    return entry if entry is not None and entry.multi_select and entry.choices else None


def multi_keyboard(adapter: Any, clarify_id: str, count: int, selected: set[int]) -> Any:
    """One toggle row per choice, then Other and Send; callback data stays under Telegram's 64 bytes."""
    from plugins.platforms.telegram.rich_control import _adapter_mod, _tg_buttons
    button, markup = _tg_buttons(adapter)
    t = _adapter_mod(adapter).t
    rows = [[button(f"{'☑' if idx in selected else '☐'} {idx + 1}", callback_data=f"cl:{clarify_id}:t{idx}")]
            for idx in range(count)]
    rows.append([button(t("platform.telegram.prompt.other"), callback_data=f"cl:{clarify_id}:other")])
    rows.append([button(t("platform.telegram.prompt.send"), callback_data=f"cl:{clarify_id}:go")])
    return markup(rows)


def multi_prompt_extras(adapter: Any, clarify_id: str, count: int) -> Optional[tuple[str, Any]]:
    """``(hint_html, keyboard)`` for a multi-select prompt, None for a single-select one."""
    from plugins.platforms.telegram.rich_control import _adapter_mod
    t = _adapter_mod(adapter).t
    if pending_multi_entry(clarify_id) is None:
        return None
    return (f"\n\n<i>{html.escape(t('platform.telegram.prompt.multi_hint'))}</i>",
            multi_keyboard(adapter, clarify_id, count, set()))


async def handle_multi_token(adapter: Any, query: Any, clarify_id: str, token: str, prompt: Any,
                             user_display: str) -> bool:
    """Handle a ``t<idx>`` toggle or the ``go`` Send tap; False when *token* is neither."""
    from plugins.platforms.telegram.callback_answer import answer_callback
    from plugins.platforms.telegram.rich_control import _adapter_mod
    _toast = _adapter_mod(adapter)._toast
    is_toggle = token.startswith("t") and token[1:].isdigit()
    if not is_toggle and token != "go":
        return False
    entry = pending_multi_entry(clarify_id)
    if entry is None:  # timed out, answered by text, or reset: retire the card instead of a dead keyboard
        adapter._clarify_state.pop(clarify_id, None)
        adapter._clarify_multi.pop(clarify_id, None)
        await adapter._notify_clarify_expired(query, user_display)
        return True
    idx = int(token[1:]) if is_toggle else -1
    if is_toggle and not 0 <= idx < len(entry.choices):
        await answer_callback(query, _toast("platform.telegram.prompt.invalid_choice"))
        return True
    selected = adapter._clarify_multi.setdefault(clarify_id, set())
    if is_toggle:
        await _toggle(adapter, query, clarify_id, entry, selected, idx, user_display, prompt=prompt)
        return True
    # The tool strips the "(Recommended)" display label per item when it decodes the array.
    labels = [str(entry.choices[i]).strip() for i in sorted(selected) if i < len(entry.choices)]
    if not labels:
        await answer_callback(query, _toast("platform.telegram.prompt.select_one"))
        return True
    await resolve_clarify_choice(adapter, query, clarify_id, prompt, json.dumps(labels, ensure_ascii=False),
                                 user_display, shown=", ".join(labels))
    return True


async def _toggle(adapter: Any, query: Any, clarify_id: str, entry: Any, selected: set[int], idx: int,
                  user_display: str, *, prompt: Any = None) -> None:
    """Flip *idx* only once Telegram may show the new ticks, so Send never submits a pick the card hides."""
    from telegram.error import TelegramError
    from plugins.platforms.telegram.callback_answer import answer_callback
    from plugins.platforms.telegram.rich_control import _adapter_mod, edit_rich_api
    from plugins.platforms.telegram.telegram_clarify_ui import (
        build_clarify_legacy_keyboard, build_clarify_rich_card, get_clarify_meta,
    )
    from plugins.platforms.telegram.telegram_send_errors import MAY_HAVE_DELIVERED, send_error_kind
    from tools.clarify_gateway import get_pending
    _toast = _adapter_mod(adapter)._toast
    new_selected = selected ^ {idx}
    meta = get_clarify_meta(adapter, clarify_id) or {}
    use_inline = bool(meta.get("use_inline", False))
    failure = None
    rich_failed = False

    msg = getattr(query, "message", None)
    if getattr(prompt, "is_rich", False) and msg is not None and getattr(adapter, "_bot", None) is not None:
        _, rich_md = build_clarify_rich_card(
            adapter, clarify_id, meta.get("question", entry.question), entry.choices,
            multi_select=True, selected=new_selected,
            multi_hint=meta.get("multi_hint", ""), use_inline=use_inline,
        )
        res = await edit_rich_api(
            adapter, str(msg.chat_id), str(msg.message_id), rich_md, reply_markup=None,
        )
        if res is None or not res.success:
            raw = getattr(res, "raw_response", None) if res is not None else None
            if not (isinstance(raw, dict) and raw.get("delivery_uncertain")):
                rich_failed = True
                logger.warning("Telegram clarify rich toggle not applied (id=%s): %s", clarify_id, getattr(res, "error", "rejected"))
            else:
                logger.warning("Telegram clarify rich toggle edit unconfirmed (id=%s)", clarify_id)
    else:
        try:
            kb = build_clarify_legacy_keyboard(
                adapter, clarify_id, entry.choices, multi_select=True, selected=new_selected, use_inline=use_inline,
            )
            await query.edit_message_reply_markup(reply_markup=kb)
        except TelegramError as exc:
            failure = exc
    # A reset or timeout while the edit was in flight retired this question: retire the card too.
    if get_pending(clarify_id) is not entry:
        adapter._clarify_state.pop(clarify_id, None)
        adapter._clarify_multi.pop(clarify_id, None)
        await adapter._notify_clarify_expired(query, user_display)
        return
    if rich_failed:
        await answer_callback(query, _toast("platform.telegram.prompt.toggle_failed"))
        return
    # "Not modified" proves the card already shows the requested ticks (an earlier unconfirmed edit
    # that did not land, re-tapped): adopt them, or every later tap is refused the same way.
    if failure is not None and "not modified" not in str(failure).lower():
        if send_error_kind(failure) not in MAY_HAVE_DELIVERED:  # refused, flood-waited or never sent
            logger.warning("Telegram clarify toggle not applied (id=%s): %s", clarify_id, failure)
            await answer_callback(query, _toast("platform.telegram.prompt.toggle_failed"))
            return
        # The request left and no answer came back: the edit may be on screen, so keep the flip.
        logger.warning("Telegram clarify toggle edit unconfirmed (id=%s): %s", clarify_id, failure)
    selected.symmetric_difference_update({idx})
    await answer_callback(query, _toast("platform.telegram.prompt.selected_count", count=len(selected)))


async def resolve_clarify_choice(adapter: Any, query: Any, clarify_id: str, prompt: Any, resolved_text: str,
                                 user_display: str, shown: Optional[str] = None) -> None:
    """Resolve the pending entry with *resolved_text* and replace the prompt body with *shown*
    (default: the same text); an entry already gone gets the expired notice."""
    from plugins.platforms.telegram.callback_answer import answer_callback
    from plugins.platforms.telegram.telegram_clarify_binding import log_resolved
    shown = resolved_text if shown is None else shown
    adapter._clarify_state.pop(clarify_id, None)
    adapter._clarify_multi.pop(clarify_id, None)
    from tools.clarify_gateway import resolve_gateway_clarify
    resolved = resolve_gateway_clarify(clarify_id, resolved_text)  # a locked dict read + Event.set
    if not resolved:  # entry evicted / gateway restarted between ask and tap
        await adapter._notify_clarify_expired(query, user_display)
        logger.warning("Telegram clarify button: resolve_gateway_clarify returned False (id=%s)", clarify_id)
        return
    await answer_callback(query, f"✓ {shown[:60]}")
    from plugins.platforms.telegram.rich_control import (
        _tg_parse_mode, drop_clarify_body, edit_query_rich_or_legacy, escape_rich_inline, get_clarify_body,
    )
    from plugins.platforms.telegram.telegram_clarify_ui import drop_clarify_meta
    msg = getattr(query, "message", None)
    base_body = get_clarify_body(adapter, clarify_id, msg)
    drop_clarify_body(adapter, clarify_id)
    drop_clarify_meta(adapter, clarify_id)
    rich_md = f"{base_body}\n\n**{escape_rich_inline(user_display)}:** {shown}"
    body = html.escape(getattr(msg, "text", None) or "")
    legacy_html = f"❓ {body}\n\n<b>{html.escape(user_display)}:</b> {html.escape(shown)}"
    await edit_query_rich_or_legacy(
        adapter, query, rich_md, reply_markup=None, legacy_text=legacy_html, legacy_parse_mode=_tg_parse_mode(adapter, "HTML"))
    log_resolved(query, clarify_id, prompt, shown, user_display)
