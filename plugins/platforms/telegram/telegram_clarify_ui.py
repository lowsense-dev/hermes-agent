"""Telegram clarify UI with Bot API 10.1 centered ``<tg-button-row>`` buttons and inline-query input.

Renders clarify prompts using in-message ``<tg-button-row align="center">`` + ``<tg-button>`` blocks
on the Rich Messages path (with clean ``InlineKeyboardMarkup`` fallback when Rich Messages are
disabled or refused), supports single-select, multi-select toggles, Skip, and custom free-text
answers via Telegram's ``switch_inline_query_current_chat`` + ``InlineQueryHandler``.

Custom inline answers resolve through BOTH ``ChosenInlineResultHandler`` (when ``/setinlinefeedback``
is enabled in BotFather) and ``via_bot`` message interception (when feedback is off, Telegram's
default), deduplicating across the two paths and best-effort deleting the echo message in DMs so
the chat stays clean.
"""

from __future__ import annotations

import contextlib
import hashlib
import html as _html
import logging
import time
from typing import Any, Optional, Sequence

logger = logging.getLogger("plugins.platforms.telegram.adapter")

CLARIFY_INLINE_PREFIX = "cl:"
_CLARIFY_META_CAP = 512
_INLINE_CACHE_CAP = 256
_INLINE_CACHE_TTL_S = 300.0
_INLINE_CONSUMED_TTL_S = 30.0
_CHOICE_ROW_MAX = 4
_SHORT_CHOICE_LABEL_MAX = 18
_INLINE_HINT_SENTINEL = "\u2063"  # invisible separator for harmless noop hint article if tapped empty


def _store(adapter: Any, attr: str) -> dict:
    store = adapter.__dict__.get(attr)
    if store is None:
        store = adapter.__dict__[attr] = {}
    return store


def _prune_bounded(store: dict, *, cap: int, ttl: Optional[float] = None, now: Optional[float] = None) -> None:
    if ttl is not None:
        cutoff = (time.monotonic() if now is None else now) - ttl
        stale = [k for k, v in store.items() if isinstance(v, dict) and v.get("ts", 0.0) < cutoff]
        for k in stale:
            store.pop(k, None)
    while len(store) > cap:
        store.pop(next(iter(store)))


def remember_clarify_meta(
    adapter: Any,
    clarify_id: str,
    *,
    question: str,
    choices: Optional[list[str]],
    multi_select: bool,
    multi_hint: str = "",
    use_inline: bool = True,
) -> None:
    store = _store(adapter, "_clarify_ui_meta")
    store.pop(clarify_id, None)
    store[clarify_id] = {
        "question": question,
        "choices": list(choices) if choices else None,
        "multi_select": bool(multi_select),
        "multi_hint": multi_hint,
        "use_inline": bool(use_inline),
    }
    _prune_bounded(store, cap=_CLARIFY_META_CAP)


def get_clarify_meta(adapter: Any, clarify_id: str) -> Optional[dict[str, Any]]:
    return (_store(adapter, "_clarify_ui_meta")).get(clarify_id)


def drop_clarify_meta(adapter: Any, clarify_id: str) -> None:
    (adapter.__dict__.get("_clarify_ui_meta") or {}).pop(clarify_id, None)


def bot_supports_inline(adapter: Any) -> Optional[bool]:
    """Return True/False if the live Bot object explicitly reports ``supports_inline_queries``,
    or None when unknown (e.g. mocked test doubles)."""
    bot = getattr(adapter, "_bot", None)
    if bot is None:
        return None
    for candidate in (bot, getattr(bot, "bot", None), getattr(bot, "_bot_user", None)):
        if candidate is None:
            continue
        try:
            val = getattr(candidate, "supports_inline_queries", None)
        except Exception:
            val = None
        if isinstance(val, bool):
            return val
    return None


def _clean_choice_labels(choices: Sequence[Any]) -> tuple[list[str], list[bool]]:
    """Return ``(button_labels, is_recommended_flags)`` for clarify choice buttons.

    Short single-line choices (all <= 18 chars after stripping ``(Recommended)``) render with their
    own text on the button; longer or multiline choices use compact ``1``, ``2``, ... labels matching
    the numbered list above the button row.
    """
    from tools.clarify_tool import strip_recommended

    stripped_list: list[str] = []
    rec_flags: list[bool] = []
    for raw in choices:
        s = str(raw or "").strip()
        bare = strip_recommended(s)
        stripped_list.append(bare)
        rec_flags.append(bool(s and bare != s))

    use_text = (
        0 < len(stripped_list) <= _CHOICE_ROW_MAX
        and all(label and "\n" not in label and len(label) <= _SHORT_CHOICE_LABEL_MAX for label in stripped_list)
    )
    if use_text:
        return stripped_list, rec_flags
    return [str(i + 1) for i in range(len(choices))], rec_flags


def _tg_btn(
    label_html: str,
    *,
    btn_type: str,
    data: Optional[str] = None,
    query: Optional[str] = None,
    style: Optional[str] = None,
) -> str:
    attrs = [f'type="{btn_type}"']
    if style:
        attrs.append(f'style="{style}"')
    if data is not None:
        attrs.append(f'data="{_html.escape(data, quote=True)}"')
    if query is not None:
        attrs.append(f'query="{_html.escape(query, quote=True)}"')
    return f'<tg-button {" ".join(attrs)}>{label_html}</tg-button>'


def _tg_row(buttons: Sequence[str], *, align: str = "center") -> str:
    items = [b for b in buttons if b]
    if not items:
        return ""
    return f'<tg-button-row align="{align}">{"".join(items)}</tg-button-row>'


def _chunked(items: Sequence[Any], size: int) -> list[list[Any]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _button_icon(adapter: Any, symbol: str) -> str:
    enabled = bool(getattr(adapter, "_custom_emojis_enabled", False))
    if enabled:
        from plugins.platforms.telegram.custom_emojis import custom_emoji_html
        return custom_emoji_html(symbol, enabled=True)
    return _html.escape(symbol, quote=False)


def _short_other_label(adapter: Any, *, open_ended: bool = False) -> str:
    """Concise label for the custom-answer button (strip leading emoji from locale string)."""
    from plugins.platforms.telegram.rich_control import _adapter_mod

    if open_ended:
        return "Reply"
    t = _adapter_mod(adapter).t
    raw = str(t("platform.telegram.prompt.other") or "Other").strip()
    for prefix in ("✏️", "✏", "✎"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
    return raw or "Other"


def _short_send_label(adapter: Any) -> str:
    from plugins.platforms.telegram.rich_control import _adapter_mod

    t = _adapter_mod(adapter).t
    raw = str(t("platform.telegram.prompt.send") or "Send").strip()
    for prefix in ("✅", "✓", "✔"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
    return raw or "Send"


def build_clarify_rich_buttons(
    adapter: Any,
    clarify_id: str,
    choices: Optional[Sequence[Any]],
    *,
    multi_select: bool = False,
    selected: Optional[set[int]] = None,
    use_inline: bool = True,
) -> str:
    """Build Bot API 10.1 centered ``<tg-button-row align="center">`` blocks for a clarify card."""
    rows: list[str] = []
    sel = selected or set()

    if choices:
        labels, rec_flags = _clean_choice_labels(choices)
        has_rec = any(rec_flags)
        choice_buttons: list[str] = []
        if multi_select:
            unchecked_icon = _button_icon(adapter, "☐")
            for idx, label in enumerate(labels):
                esc = _html.escape(label, quote=False)
                if idx in sel:
                    # Colored buttons avoid <tg-emoji> so icons stay crisp on accent backgrounds.
                    choice_buttons.append(
                        _tg_btn(f"✓ {esc}", btn_type="callback_data", data=f"cl:{clarify_id}:t{idx}", style="primary")
                    )
                else:
                    choice_buttons.append(
                        _tg_btn(f"{unchecked_icon} {esc}", btn_type="callback_data", data=f"cl:{clarify_id}:t{idx}")
                    )
        else:
            for idx, label in enumerate(labels):
                esc = _html.escape(label, quote=False)
                # Highlight the recommended option (or all choice buttons if none is recommended).
                style = "primary" if (rec_flags[idx] if has_rec else True) else None
                choice_buttons.append(
                    _tg_btn(esc, btn_type="callback_data", data=f"cl:{clarify_id}:{idx}", style=style)
                )
        for chunk in _chunked(choice_buttons, _CHOICE_ROW_MAX):
            rows.append(_tg_row(chunk, align="center"))

    # Action row: [Send (multi)] + [Other / Reply (inline or callback)] + [Skip]
    actions: list[str] = []
    if choices and multi_select:
        send_word = _html.escape(_short_send_label(adapter), quote=False)
        send_text = f"✓ {send_word} ({len(sel)})" if sel else f"✓ {send_word}"
        actions.append(_tg_btn(send_text, btn_type="callback_data", data=f"cl:{clarify_id}:go", style="success"))

    edit_icon = _button_icon(adapter, "✏️")
    other_word = _html.escape(_short_other_label(adapter, open_ended=not bool(choices)), quote=False)
    other_html = f"{edit_icon} {other_word}" if edit_icon else other_word
    if use_inline:
        actions.append(
            _tg_btn(other_html, btn_type="switch_inline_query_current_chat", query=f"{CLARIFY_INLINE_PREFIX}{clarify_id} ")
        )
    else:
        actions.append(_tg_btn(other_html, btn_type="callback_data", data=f"cl:{clarify_id}:other"))

    skip_icon = _button_icon(adapter, "⏭")
    skip_html = f"{skip_icon} Skip" if skip_icon else "Skip"
    actions.append(_tg_btn(skip_html, btn_type="callback_data", data=f"cl:{clarify_id}:skip"))
    rows.append(_tg_row(actions, align="center"))
    return "\n".join(rows)


def build_clarify_rich_card(
    adapter: Any,
    clarify_id: str,
    question: str,
    choices: Optional[Sequence[Any]],
    *,
    multi_select: bool = False,
    selected: Optional[set[int]] = None,
    multi_hint: str = "",
    use_inline: bool = True,
) -> tuple[str, str]:
    """Return ``(base_markdown_without_buttons, full_markdown_with_centered_tg_buttons)``."""
    from plugins.platforms.telegram.rich_control import format_clarify_rich

    base_md, body_md = format_clarify_rich(question, list(choices) if choices else None, multi_hint=multi_hint)
    buttons_html = build_clarify_rich_buttons(
        adapter, clarify_id, choices, multi_select=multi_select, selected=selected, use_inline=use_inline,
    )
    full_md = f"{body_md}\n\n{buttons_html}" if buttons_html else body_md
    return base_md, full_md


def build_clarify_legacy_keyboard(
    adapter: Any,
    clarify_id: str,
    choices: Optional[Sequence[Any]],
    *,
    multi_select: bool = False,
    selected: Optional[set[int]] = None,
    use_inline: bool = True,
) -> Any:
    """Fallback ``InlineKeyboardMarkup`` when Rich Messages are disabled or declined."""
    from plugins.platforms.telegram.rich_control import _tg_buttons

    button, markup = _tg_buttons(adapter)
    sel = selected or set()
    rows: list[list[Any]] = []
    if choices:
        labels, _ = _clean_choice_labels(choices)
        if multi_select:
            btns = [
                button(f"{'☑' if idx in sel else '☐'} {label}", callback_data=f"cl:{clarify_id}:t{idx}")
                for idx, label in enumerate(labels)
            ]
        else:
            btns = [button(label, callback_data=f"cl:{clarify_id}:{idx}") for idx, label in enumerate(labels)]
        rows.extend(_chunked(btns, _CHOICE_ROW_MAX))

    other_label = f"✏️ {_short_other_label(adapter, open_ended=not bool(choices))}"
    action_row: list[Any] = []
    if choices and multi_select:
        send_word = _short_send_label(adapter)
        action_row.append(button(f"✅ {send_word} ({len(sel)})" if sel else f"✅ {send_word}", callback_data=f"cl:{clarify_id}:go"))
    if use_inline:
        action_row.append(button(other_label, switch_inline_query_current_chat=f"{CLARIFY_INLINE_PREFIX}{clarify_id} "))
    else:
        action_row.append(button(other_label, callback_data=f"cl:{clarify_id}:other"))
    action_row.append(button("⏭ Skip", callback_data=f"cl:{clarify_id}:skip"))
    rows.append(action_row)
    return markup(rows)


def _remember_inline_candidate(adapter: Any, *, user_id: str, clarify_id: str, answer_text: str, result_id: str) -> None:
    now = time.monotonic()
    by_text = _store(adapter, "_clarify_inline_cache")
    by_id = _store(adapter, "_clarify_inline_by_id")
    record = {"clarify_id": clarify_id, "answer_text": answer_text, "user_id": user_id, "result_id": result_id, "ts": now}
    by_text[(user_id, answer_text)] = record
    by_id[result_id] = record
    _prune_bounded(by_text, cap=_INLINE_CACHE_CAP, ttl=_INLINE_CACHE_TTL_S, now=now)
    _prune_bounded(by_id, cap=_INLINE_CACHE_CAP, ttl=_INLINE_CACHE_TTL_S, now=now)


def _mark_inline_consumed(adapter: Any, *, user_id: str, answer_text: str) -> None:
    now = time.monotonic()
    consumed = _store(adapter, "_clarify_inline_consumed")
    consumed[(user_id, answer_text)] = {"ts": now}
    _prune_bounded(consumed, cap=_INLINE_CACHE_CAP, ttl=_INLINE_CONSUMED_TTL_S, now=now)


def _clarify_result_id(user_id: str, clarify_id: str, answer_text: str) -> str:
    digest = hashlib.sha256(f"{user_id}:{clarify_id}:{answer_text}".encode("utf-8")).hexdigest()[:12]
    return f"cl:{clarify_id}:{digest}"[:64]


def _clarify_authorized_for_user(adapter: Any, clarify_id: str, user_id: str) -> bool:
    try:
        from gateway.approval_actor import clarify_refusal
        return clarify_refusal(clarify_id, user_id, extra=adapter.config.extra) is None
    except Exception:
        return True


def _parse_clarify_inline_query(raw_query: str) -> Optional[tuple[str, str]]:
    """Parse ``cl:<clarify_id>[ <answer_text>]`` -> ``(clarify_id, answer_text)`` or None."""
    s = (raw_query or "").lstrip()
    if not s.startswith(CLARIFY_INLINE_PREFIX):
        return None
    rest = s[len(CLARIFY_INLINE_PREFIX) :]
    cid, _, tail = rest.partition(" ")
    cid = cid.strip()
    if not cid:
        return None
    return cid, tail.strip()


def _make_clarify_article(
    adapter: Any,
    *,
    user_id: str,
    clarify_id: str,
    question: str,
    answer_text: str,
    title: Optional[str] = None,
) -> Any:
    from telegram import InlineQueryResultArticle, InputTextMessageContent

    result_id = _clarify_result_id(user_id, clarify_id, answer_text)
    _remember_inline_candidate(
        adapter, user_id=user_id, clarify_id=clarify_id, answer_text=answer_text, result_id=result_id,
    )
    q_preview = " ".join(str(question or "").split())[:92]
    return InlineQueryResultArticle(
        id=result_id,
        title=(title or f"✓ {answer_text[:60]}")[:128],
        description=f"↩ {q_preview}" if q_preview else "Send answer to question",
        input_message_content=InputTextMessageContent(answer_text[:4096]),
    )


async def handle_clarify_inline_query(
    adapter: Any, inline_query: Any, *, user_id: str,
) -> bool:
    """Handle ``@bot cl:<clarify_id> <answer>`` inline queries. Returns True if owned & answered."""
    raw_query = getattr(inline_query, "query", "") or ""
    parsed = _parse_clarify_inline_query(raw_query)
    if parsed is None:
        return False
    clarify_id, answer_text = parsed
    from telegram import InlineQueryResultArticle, InputTextMessageContent
    from tools.clarify_gateway import get_pending

    entry = get_pending(clarify_id)
    if entry is None or not _clarify_authorized_for_user(adapter, clarify_id, user_id):
        adapter._accept_update()
        await inline_query.answer([], cache_time=0, is_personal=True)
        return True

    articles: list[Any] = []
    if answer_text:
        articles.append(
            _make_clarify_article(
                adapter, user_id=user_id, clarify_id=clarify_id,
                question=entry.question, answer_text=answer_text,
            )
        )
    else:
        q_preview = " ".join(str(entry.question or "").split())[:96]
        articles.append(
            InlineQueryResultArticle(
                id=f"cl:{clarify_id}:hint"[:64],
                title="✏️ Type your answer after the prefix...",
                description=q_preview or "Type your custom answer to send it",
                input_message_content=InputTextMessageContent(_INLINE_HINT_SENTINEL),
            )
        )
        # Also offer quick-pick choices right inside the inline popup before typing.
        for idx, choice in enumerate(entry.choices or ()):
            label = str(choice).strip()
            if label:
                articles.append(
                    _make_clarify_article(
                        adapter, user_id=user_id, clarify_id=clarify_id,
                        question=entry.question, answer_text=label,
                        title=f"{idx + 1}. {label[:60]}",
                    )
                )

    adapter._accept_update()
    await inline_query.answer(articles[:50], cache_time=0, is_personal=True)
    return True


def prepend_active_clarify_inline_articles(adapter: Any, query_text: str, user_id: str) -> list[Any]:
    """If *user_id* types free text in ``@bot <text>`` (no leading ``/``) while an authorized clarify
    prompt is pending, prepend a quick-answer article above the normal command picker."""
    text = (query_text or "").strip()
    if not text or text.startswith("/") or text.startswith(CLARIFY_INLINE_PREFIX):
        return []
    from tools.clarify_gateway import get_pending

    state = getattr(adapter, "_clarify_state", None) or {}
    # Most recently sent pending prompt owned/answerable by this user wins.
    for clarify_id in reversed(list(state.keys())):
        entry = get_pending(clarify_id)
        if entry is None:
            continue
        if not _clarify_authorized_for_user(adapter, clarify_id, user_id):
            continue
        return [
            _make_clarify_article(
                adapter, user_id=user_id, clarify_id=clarify_id,
                question=entry.question, answer_text=text,
                title=f"💬 Answer: {text[:54]}",
            )
        ]
    return []


async def _edit_clarify_card_settled(
    adapter: Any,
    clarify_id: str,
    prompt: Any,
    *,
    footer_rich: str,
    footer_html: str,
) -> None:
    """Replace the clarify card body with a settled (button-less) message via Rich or legacy HTML."""
    from plugins.platforms.telegram.rich_control import (
        _tg_parse_mode, drop_clarify_body, edit_rich_api, get_clarify_body,
    )
    from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id

    base_body = get_clarify_body(adapter, clarify_id, None)
    drop_clarify_body(adapter, clarify_id)
    drop_clarify_meta(adapter, clarify_id)
    chat_id = getattr(prompt, "chat_id", None)
    message_id = getattr(prompt, "message_id", None)
    if not chat_id or not message_id or getattr(adapter, "_bot", None) is None:
        return

    rich_md = f"{base_body}\n\n{footer_rich}"
    if adapter._rich_transport_available() and adapter._rich_content_ok(rich_md):
        res = await edit_rich_api(adapter, str(chat_id), str(message_id), rich_md, reply_markup=None)
        if res is not None and res.success:
            return

    legacy_html = f"{_html.escape(base_body)}\n\n{footer_html}"
    if getattr(adapter, "_custom_emojis_enabled", False):
        from plugins.platforms.telegram.custom_emojis import apply_custom_emojis_html
        legacy_html = apply_custom_emojis_html(legacy_html)
    with contextlib.suppress(Exception):
        await adapter._bot.edit_message_text(
            chat_id=normalize_telegram_chat_id(str(chat_id)),
            message_id=int(str(message_id)),
            text=legacy_html,
            parse_mode=_tg_parse_mode(adapter, "HTML", allow_string=True),
            reply_markup=None,
        )


async def _resolve_clarify_from_inline(
    adapter: Any,
    clarify_id: str,
    answer_text: str,
    *,
    user_id: str,
    user_display: str,
    chat_id: Optional[str] = None,
) -> bool:
    """Resolve a pending clarify from an inline query pick and settle its card."""
    from plugins.platforms.telegram.rich_control import escape_rich_inline
    from tools.clarify_gateway import resolve_gateway_clarify

    if not answer_text or answer_text == _INLINE_HINT_SENTINEL:
        return False
    prompt = getattr(adapter, "_clarify_state", {}).get(clarify_id)
    if prompt is None:
        return False
    if chat_id is not None and prompt.chat_id is not None and str(chat_id) != str(prompt.chat_id):
        logger.warning(
            "[%s] Ignoring cross-chat inline clarify answer (id=%s expected=%s got=%s)",
            adapter.name, clarify_id, prompt.chat_id, chat_id,
        )
        return False
    if not _clarify_authorized_for_user(adapter, clarify_id, user_id):
        return False
    if not resolve_gateway_clarify(clarify_id, answer_text):
        return False

    adapter._clarify_state.pop(clarify_id, None)
    adapter._clarify_multi.pop(clarify_id, None)
    with contextlib.suppress(Exception):
        if prompt.chat_id:
            adapter.resume_typing_for_chat(str(prompt.chat_id))
    await _edit_clarify_card_settled(
        adapter,
        clarify_id,
        prompt,
        footer_rich=f"**{escape_rich_inline(user_display)}:** {answer_text}",
        footer_html=f"<b>{_html.escape(user_display)}:</b> {_html.escape(answer_text)}",
    )
    logger.info("Telegram clarify resolved via inline query (id=%s, len=%d)", clarify_id, len(answer_text))
    return True


async def handle_clarify_chosen_inline_result(adapter: Any, chosen: Any) -> None:
    """Handle ``ChosenInlineResult`` updates (fires when ``/setinlinefeedback`` is enabled)."""
    result_id = str(getattr(chosen, "result_id", "") or "")
    raw_query = str(getattr(chosen, "query", "") or "")
    from_user = getattr(chosen, "from_user", None)
    user_id = str(getattr(from_user, "id", "") or "").strip()
    if not user_id:
        return
    if result_id.endswith(":hint") and result_id.startswith(CLARIFY_INLINE_PREFIX):
        adapter._accept_update()
        return

    clarify_id: Optional[str] = None
    answer_text: Optional[str] = None
    cached = (_store(adapter, "_clarify_inline_by_id")).get(result_id)
    if cached and cached.get("user_id") == user_id:
        clarify_id = cached["clarify_id"]
        answer_text = cached["answer_text"]
    elif (parsed := _parse_clarify_inline_query(raw_query)) is not None:
        clarify_id, answer_text = parsed

    if not clarify_id or not answer_text:
        return

    try:
        authorized = adapter._is_callback_user_authorized(
            user_id, chat_id=user_id, chat_type="private", user_name=getattr(from_user, "username", None),
        )
    except Exception:
        authorized = False
    if not authorized:
        return

    adapter._accept_update()
    user_display = getattr(from_user, "first_name", None) or "User"
    if await _resolve_clarify_from_inline(
        adapter, clarify_id, answer_text, user_id=user_id, user_display=user_display,
    ):
        _mark_inline_consumed(adapter, user_id=user_id, answer_text=answer_text)


async def _delete_message_best_effort(adapter: Any, msg: Any) -> None:
    bot = getattr(adapter, "_bot", None)
    chat_id = getattr(msg, "chat_id", None)
    message_id = getattr(msg, "message_id", None)
    if bot is None or chat_id is None or message_id is None:
        return
    with contextlib.suppress(Exception):
        await bot.delete_message(chat_id=chat_id, message_id=message_id)


async def consume_clarify_inline_reply(adapter: Any, msg: Any) -> bool:
    """Intercept a ``via_bot`` message produced by picking a clarify inline-query result.

    Handles both modes seamlessly:
    - If ``ChosenInlineResult`` already resolved the prompt, absorbs and deletes the redundant echo.
    - If ``/setinlinefeedback`` is off (Telegram default), resolves the prompt directly here, edits
      the clarify card, and best-effort deletes the echo so no duplicate turn starts.
    """
    via_bot = getattr(msg, "via_bot", None)
    bot_id = getattr(getattr(adapter, "_bot", None), "id", None)
    if via_bot is None or bot_id is None or getattr(via_bot, "id", None) != bot_id:
        return False

    raw_text = getattr(msg, "text", None) or ""
    if raw_text == _INLINE_HINT_SENTINEL:
        adapter._accept_update()
        await _delete_message_best_effort(adapter, msg)
        return True

    text = raw_text.strip()
    from_user = getattr(msg, "from_user", None)
    user_id = str(getattr(from_user, "id", "") or "").strip()
    if not text or not user_id:
        return False

    now = time.monotonic()
    consumed = _store(adapter, "_clarify_inline_consumed")
    _prune_bounded(consumed, cap=_INLINE_CACHE_CAP, ttl=_INLINE_CONSUMED_TTL_S, now=now)
    if consumed.pop((user_id, text), None) is not None:
        adapter._accept_update()
        await _delete_message_best_effort(adapter, msg)
        return True

    by_text = _store(adapter, "_clarify_inline_cache")
    _prune_bounded(by_text, cap=_INLINE_CACHE_CAP, ttl=_INLINE_CACHE_TTL_S, now=now)
    record = by_text.get((user_id, text))
    if record is None:
        return False

    clarify_id = record["clarify_id"]
    answer_text = record["answer_text"]
    user_display = getattr(from_user, "first_name", None) or "User"
    chat_id = str(getattr(msg, "chat_id", "") or "") or None
    resolved = await _resolve_clarify_from_inline(
        adapter, clarify_id, answer_text, user_id=user_id, user_display=user_display, chat_id=chat_id,
    )
    by_text.pop((user_id, text), None)
    if resolved:
        adapter._accept_update()
        await _delete_message_best_effort(adapter, msg)
        return True
    return False


async def retire_clarify_card(adapter: Any, clarify_id: str, notice: str) -> None:
    """Gateway hook for a clarify that ended without a button click (timeout, /stop, /new, typed
    answer, superseding prose): rewrite the card button-less with *notice*."""
    prompt = getattr(adapter, "_clarify_state", {}).pop(clarify_id, None)
    getattr(adapter, "_clarify_multi", {}).pop(clarify_id, None)
    if prompt is None:
        drop_clarify_meta(adapter, clarify_id)
        return
    clean_notice = str(notice or "").strip() or "Closed."
    await _edit_clarify_card_settled(
        adapter,
        clarify_id,
        prompt,
        footer_rich=f"_{clean_notice}_",
        footer_html=f"<i>{_html.escape(clean_notice)}</i>",
    )
