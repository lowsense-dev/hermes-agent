"""Rich Bot API 10.1 helpers for Telegram control cards, button edits, notices, and previews.

Kept apart from ``plugins/platforms/telegram/adapter.py`` (which is at its file-line cap) so
interactive prompts (exec approvals, clarify cards, model/choice pickers, slash confirmations,
update prompts, vault code cards), callback edits, and operational notices render consistently via
``sendRichMessage`` / ``editMessageText(rich_message=...)`` while keeping clean MarkdownV2/HTML
fallbacks whenever Rich Messages are disabled or refused by Telegram.
"""

from __future__ import annotations

import contextlib
import html as _html
import importlib
import logging
import re
import sys
from types import SimpleNamespace
from typing import Any, Callable, Optional

from gateway.platforms.base import SendResult
from plugins.platforms.telegram.rich_markdown import closes_fence, fence_opener
from plugins.platforms.telegram.telegram_entities import rich_message_text

logger = logging.getLogger("plugins.platforms.telegram.adapter")

_PROMPT_BODY_CAP = 512
_CLARIFY_BASE_CAP = 512
_RICH_INLINE_ESCAPE_RE = re.compile(r"([\\*_`\[\]])")


def _adapter_mod(adapter: Any = None) -> Any:
    """Resolve the active adapter module (plugin loader alias in gateway, package path in tests)."""
    if adapter is not None:
        mod = sys.modules.get(type(adapter).__module__)
        if mod is not None:
            return mod
    from plugins.platforms.telegram import adapter as _fallback_mod
    return _fallback_mod


def _tg_attr(adapter: Any, name: str, tg_module: str) -> Any:
    """Return a PTB class/enum from *adapter*'s module if bound (preserving test patches), else from PTB."""
    val = getattr(_adapter_mod(adapter), name, None)
    if val is not None and val is not Any:
        return val
    return getattr(importlib.import_module(tg_module), name)


def _tg_parse_mode(adapter: Any, member: str, *, allow_string: bool = False) -> Any:
    """Resolve ``ParseMode.<member>`` safely across lazy-installed PTB / test stubs."""
    mod = _adapter_mod(adapter)
    pm = getattr(mod, "ParseMode", None)
    if pm is None:
        try:
            pm = importlib.import_module("telegram.constants").ParseMode
        except Exception:  # health: allow BLE001 -- headless envs may mock or omit telegram.constants
            pm = None
    if pm is not None and hasattr(pm, member):
        return getattr(pm, member)
    if allow_string:
        return "MarkdownV2" if member == "MARKDOWN_V2" else member
    return None


def _tg_buttons(adapter: Any) -> tuple[Any, Any]:
    """Return live ``(InlineKeyboardButton, InlineKeyboardMarkup)`` classes."""
    return (
        _tg_attr(adapter, "InlineKeyboardButton", "telegram"),
        _tg_attr(adapter, "InlineKeyboardMarkup", "telegram"),
    )


def escape_rich_inline(text: Any) -> str:
    """Escape Markdown inline syntax in plain labels inserted inside ``**...**`` / ``_..._``."""
    return _RICH_INLINE_ESCAPE_RE.sub(r"\\\1", str(text or ""))


def rich_code_span(text: Any) -> str:
    """Wrap *text* as a Markdown inline code span safe against embedded backticks."""
    s = str(text or "")
    run = max((len(m.group(0)) for m in re.finditer(r"`+", s)), default=0)
    fence = "`" * (run + 1)
    pad = " " if s.startswith("`") or s.endswith("`") else ""
    return f"{fence}{pad}{s}{pad}{fence}"


def serialize_reply_markup(reply_markup: Any) -> Any:
    """Convert real PTB markup objects (``InlineKeyboardMarkup``, ``ForceReply``) to JSON dicts for
    ``do_api_request``; pass dicts and test stand-ins through unchanged."""
    if reply_markup is None or isinstance(reply_markup, dict):
        return reply_markup
    mod = getattr(type(reply_markup), "__module__", "") or ""
    to_dict = getattr(type(reply_markup), "to_dict", None)
    if mod.startswith("telegram") and callable(to_dict):
        res = to_dict(reply_markup)
        if isinstance(res, dict):
            return res
    return reply_markup


def extract_message_text(message: Any) -> str:
    """Readable plain/flattened text of a Telegram message (handles ``rich_message`` echoes too)."""
    if message is None:
        return ""
    rich_txt = rich_message_text(message)
    plain_txt = getattr(message, "text", None) or ""
    return plain_txt if isinstance(plain_txt, str) and plain_txt else rich_txt


def _bounded_store(adapter: Any, attr: str, key: Any, value: Any, cap: int) -> None:
    store = adapter.__dict__.get(attr)
    if store is None:
        store = adapter.__dict__[attr] = {}
    store.pop(key, None)
    store[key] = value
    while len(store) > cap:
        store.pop(next(iter(store)))


def remember_prompt_body(
    adapter: Any, chat_id: Any, message_id: Any, body: str, *, deadline: str = "",
) -> None:
    """Cache the Rich Markdown body of a prompt card for resolved/expired edits."""
    if not body:
        return
    _bounded_store(adapter, "_rich_prompt_bodies", (str(chat_id), str(message_id)), (body, deadline), _PROMPT_BODY_CAP)


def resolve_prompt_body(adapter: Any, query: Any) -> tuple[str, str]:
    """Return ``(rich_body, deadline_line)`` cached for *query*'s message, else extract message text."""
    msg = getattr(query, "message", None)
    if msg is not None:
        key = (str(getattr(msg, "chat_id", "")), str(getattr(msg, "message_id", "")))
        cached = (adapter.__dict__.get("_rich_prompt_bodies") or {}).get(key)
        if isinstance(cached, tuple) and len(cached) == 2:
            return cached
    return extract_message_text(msg), ""


def remember_clarify_body(adapter: Any, clarify_id: str, body: str) -> None:
    """Cache the clean question+choices Rich Markdown body of a clarify card without footer hints."""
    if clarify_id and body:
        _bounded_store(adapter, "_rich_clarify_bases", clarify_id, body, _CLARIFY_BASE_CAP)


def get_clarify_body(adapter: Any, clarify_id: str, message: Any = None) -> str:
    """Return cached clarify base body or fall back to extracting the message text cleanly."""
    cached = (adapter.__dict__.get("_rich_clarify_bases") or {}).get(clarify_id)
    if isinstance(cached, str) and cached:
        return cached
    text = extract_message_text(message)
    if text.startswith("❓ "):
        return text
    return f"❓ {text}" if text else "❓"


def drop_clarify_body(adapter: Any, clarify_id: str) -> None:
    (adapter.__dict__.get("_rich_clarify_bases") or {}).pop(clarify_id, None)


def _format_clarify_header(question: str) -> str:
    q = str(question or "").strip()
    if not q:
        return "❓"
    lines = q.split("\n", 1)
    head = lines[0].replace("*", r"\*")
    rest = f"\n{lines[1]}" if len(lines) > 1 else ""
    return f"❓ **{head}**{rest}"


def _indent_choice(index: int, choice: Any) -> str:
    lines = str(choice).splitlines() or [""]
    prefix = f"{index}. "
    pad = " " * len(prefix)
    return "\n".join([f"{prefix}{lines[0]}", *(f"{pad}{line}" for line in lines[1:])])


def format_clarify_rich(question: str, choices: Optional[list], multi_hint: str = "") -> tuple[str, str]:
    """Return ``(base_markdown, full_markdown)`` for a clarify card in Rich Markdown."""
    base = _format_clarify_header(question)
    if choices:
        base += "\n\n" + "\n".join(_indent_choice(i + 1, c) for i, c in enumerate(choices))
    full = f"{base}\n\n_{escape_rich_inline(multi_hint)}_" if multi_hint else base
    return base, full


def format_clarify_html(question: str, choices: Optional[list], multi_hint_html: str = "") -> str:
    """Legacy HTML body for clarify cards when Rich Messages are disabled or rejected."""
    text = f"❓ {_html.escape(str(question or ''))}"
    if choices:
        text += "\n\n" + "\n".join(f"{i + 1}. {_html.escape(str(c))}" for i, c in enumerate(choices))
        if multi_hint_html:
            text += multi_hint_html
    return text


def format_exec_approval_html(adapter: Any, prompt: Any) -> str:
    """Render the legacy 4096-capped HTML approval card as fallback if rich delivery is declined."""
    from gateway.platforms.base_exec_approval import (
        approval_timeout_seconds, ea_header_text, ea_reason_label_text, ea_smart_deny_line_text,
        format_approval_deadline_line, render_exec_approval,
    )
    _bold_label_html = _adapter_mod(adapter)._bold_label_html

    class _HtmlScope:
        _EA_HEADER = f"⚠️ <b>{_html.escape(ea_header_text())}</b>\n\n"
        _EA_CODE_OPEN = "<pre>"
        _EA_CODE_CLOSE = "</pre>\n\n"
        _EA_REASON_LABEL = f"{_html.escape(ea_reason_label_text())}: "
        _EA_SMART_DENY_LINE = "\n\n" + _bold_label_html(ea_smart_deny_line_text())
        _EA_DEADLINE_PREFIX = "\n\n"
        _EA_REASON_BUDGET = 500
        _EA_CARD_CAP = adapter.MAX_MESSAGE_LENGTH
        message_len_fn = staticmethod(adapter.message_len_fn)
        _ea_fit = adapter._ea_fit

        @staticmethod
        def _ea_escape(s: str) -> str:
            return _html.escape(s)

        @staticmethod
        def _ea_deadline_line() -> str:
            return "\n\n" + _html.escape(format_approval_deadline_line(approval_timeout_seconds()))

        def _exec_approval_cmd_budget(self, description: str, smart_denied: bool) -> int:
            from gateway.platforms.base_exec_approval import exec_approval_cmd_budget
            return exec_approval_cmd_budget(self, description, smart_denied)

    scope = _HtmlScope()
    deny_only = len(prompt.actions) == 1 and prompt.actions[0][1] == "deny"
    return render_exec_approval(
        scope, prompt.command, prompt.description, prompt.smart_denied, full_command_shown=not deny_only
    )[0]


def format_picker_models_texts(
    title: str, provider_name: str, provider_tmpl: str, page_info: str,
    select_model: str, plan_line: str, extra_more: str,
) -> tuple[str, str]:
    """Return ``(rich_markdown, mdv2_source)`` for the model selection view."""
    plan_md = f"\n⚠️ {plan_line}" if plan_line else ""
    rich_extra = f"\n_{extra_more}_" if extra_more else ""
    mdv2_extra = f"\n*{extra_more}*" if extra_more else ""
    rich_line = provider_tmpl.format(provider=f"**{escape_rich_inline(provider_name)}**" if provider_name else "")
    mdv2_line = provider_tmpl.format(provider=f"*{provider_name}*" if provider_name else "")
    rich_md = (
        f"⚙️ **{escape_rich_inline(title)}**\n\n"
        f"{rich_line}{page_info}{plan_md}\n"
        f"{select_model}{rich_extra}"
    )
    mdv2_src = (
        f"⚙ *{title}*\n\n"
        f"{mdv2_line}{page_info}{plan_md}\n"
        f"{select_model}{mdv2_extra}"
    )
    return rich_md, mdv2_src


def format_picker_providers_rich(
    title: str, current_model: str, unknown_model: str, current_model_tmpl: str,
    provider_label_tmpl: str, provider_label: str, select_provider: str, page_info: str,
) -> str:
    """Clean Rich Markdown body for the top-level /model provider picker."""
    model_span = rich_code_span(current_model or unknown_model)
    model_line = current_model_tmpl.format(model=model_span)
    prov_line = provider_label_tmpl.format(provider=f"**{escape_rich_inline(provider_label)}**" if provider_label else "")
    return (
        f"⚙️ **{escape_rich_inline(title)}**\n\n"
        f"{model_line}\n"
        f"{prov_line}\n\n"
        f"{select_provider}{page_info}"
    )


def truncate_rich_preview(adapter: Any, content: str) -> Optional[str]:
    """Shorten oversized mid-stream content to fit ``RICH_MESSAGE_MAX_CHARS`` without splitting."""
    if not content:
        return None
    cap = adapter.RICH_MESSAGE_MAX_CHARS
    if adapter._content_fits_rich_limits(content):
        return content
    budget = max(512, min(cap - 512, len(content)))
    while budget >= 256:
        cut = content.rfind("\n", 0, budget)
        if cut < budget // 2:
            cut = content.rfind(" ", 0, budget)
        if cut < budget // 2:
            cut = budget
        candidate = content[:cut].rstrip()
        # Keep any unclosed code fence visually valid inside the rich preview.
        open_fence = None
        for line in candidate.splitlines():
            if open_fence is None:
                open_fence = fence_opener(line)
            elif closes_fence(line, open_fence):
                open_fence = None
        if open_fence is not None:
            candidate += f"\n{open_fence}"
        candidate += "\n\n…"
        if adapter._content_fits_rich_limits(candidate):
            return candidate
        budget = budget * 3 // 4
    return None


def _extract_message_id(msg: Any) -> Any:
    mid = msg.get("message_id") if isinstance(msg, dict) else getattr(msg, "message_id", None)
    if mid is None and isinstance(msg, dict):
        res = msg.get("result")
        if isinstance(res, dict):
            mid = res.get("message_id")
    return mid


def _normalize_sent_msg(msg: Any, chat_id: str, message_id: Any, thread_id: Optional[str]) -> Any:
    norm_id = int(message_id) if str(message_id).lstrip("-").isdigit() else message_id
    if isinstance(msg, dict):
        chat_obj = msg.get("chat") or {}
        cid = chat_obj.get("id", chat_id) if isinstance(chat_obj, dict) else chat_id
        tid = msg.get("message_thread_id") or thread_id
        return SimpleNamespace(message_id=norm_id, chat_id=cid, message_thread_id=tid, text=msg.get("text", ""))
    if getattr(msg, "chat_id", None) is not None and getattr(msg, "message_id", None) is not None:
        return msg
    chat_obj = getattr(msg, "chat", None)
    cid = getattr(msg, "chat_id", None) or getattr(chat_obj, "id", None) or chat_id
    tid = getattr(msg, "message_thread_id", None) or thread_id
    return SimpleNamespace(message_id=norm_id, chat_id=cid, message_thread_id=tid, text=getattr(msg, "text", "") or "")


async def send_rich_api(
    adapter: Any,
    chat_id: str,
    content: str,
    reply_to: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
    *,
    reply_markup: Any = None,
    thread_id: Optional[str] = None,
    reply_to_mode: Optional[str] = None,
    use_control_routing: bool = False,
    record_sent: bool = True,
) -> tuple[Optional[SendResult], Any]:
    """Send *content* via Bot API ``sendRichMessage`` with optional ``reply_markup`` and stale-topic /
    deleted-anchor retries. Returns ``(SendResult, msg_obj)`` or ``(None, None)`` to fall back."""
    mod = _adapter_mod(adapter)
    _TEXT_SEND_DEADLINE, _await_with_thread_deadline = mod._TEXT_SEND_DEADLINE, mod._await_with_thread_deadline
    from plugins.platforms.telegram.telegram_send_errors import idless_send_result

    resolved_thread = thread_id if thread_id is not None else adapter._metadata_thread_id(metadata)
    mandatory_dm_topic_anchor = False
    if use_control_routing:
        reply_to_id = adapter._reply_to_message_id_for_send(reply_to, metadata, reply_to_mode=reply_to_mode)
        thread_kwargs = adapter._thread_kwargs_for_send(
            chat_id, resolved_thread, metadata, reply_to_message_id=reply_to_id, reply_to_mode=reply_to_mode)
    else:
        routing = adapter._compute_single_send_routing(chat_id, reply_to, metadata, resolved_thread)
        if routing is None:
            return None, None
        reply_to_id, thread_kwargs = routing
        private_dm = adapter._is_private_dm_topic_send(chat_id, resolved_thread, metadata)
        mandatory_dm_topic_anchor = bool(private_dm and reply_to_id is not None and adapter._reply_to_mode != "off")

    payload = adapter._rich_payload_base(chat_id, content)
    payload.update({k: v for k, v in thread_kwargs.items() if v is not None})
    payload.update(adapter._notification_kwargs(metadata))
    if reply_to_id is not None:
        payload["reply_parameters"] = {"message_id": reply_to_id}
    if reply_markup is not None:
        payload["reply_markup"] = serialize_reply_markup(reply_markup)

    async def _call(api_payload: dict[str, Any]) -> Any:
        return await _await_with_thread_deadline(
            adapter._bot.do_api_request("sendRichMessage", api_kwargs=api_payload),
            timeout=_TEXT_SEND_DEADLINE, label="telegram-send", dump_on_blocked_loop=False,
        )

    msg = await _send_with_rich_retries(adapter, payload, mandatory_dm_topic_anchor, _call)
    if isinstance(msg, tuple):  # (SendResult | None, None) error/fallback signal
        return msg
    message_id = _extract_message_id(msg)
    if message_id is None:
        return idless_send_result(adapter.name, chat_id, "sendRichMessage"), None
    if record_sent:
        await adapter._record_sent_text(chat_id, message_id, content)
    norm_msg = _normalize_sent_msg(msg, chat_id, message_id, resolved_thread)
    return SendResult(success=True, message_id=str(message_id)), norm_msg


async def _send_with_rich_retries(
    adapter: Any,
    payload: dict[str, Any],
    mandatory_dm_topic_anchor: bool,
    call_fn: Callable[[dict[str, Any]], Any],
) -> Any:
    """Execute ``sendRichMessage`` with stale-thread and missing-anchor retries before error routing."""
    dead_topic_retry_kwargs = _adapter_mod(adapter).dead_topic_retry_kwargs

    try:
        return await call_fn(payload)
    except Exception as exc:  # health: allow BLE001 -- Bot API / mock transport boundary classifies every failure kind
        if (
            payload.get("message_thread_id") is not None
            and adapter._is_bad_request_error(exc)
            and adapter._is_thread_not_found_error(exc)
        ):
            adapter._prune_stale_dm_topic_binding(payload.get("chat_id"), payload.get("message_thread_id"))
            retried = dead_topic_retry_kwargs(payload)
            retried.pop("reply_parameters", None)
            try:
                return await call_fn(retried)
            except Exception as retry_exc:  # health: allow BLE001 -- same Bot API boundary on retry
                exc = retry_exc
        elif (
            payload.get("reply_parameters") is not None
            and not mandatory_dm_topic_anchor
            and adapter._is_reply_anchor_missing_error(exc)
        ):
            retried = dict(payload)
            retried.pop("reply_parameters", None)
            try:
                return await call_fn(retried)
            except Exception as retry_exc:  # health: allow BLE001 -- same Bot API boundary on retry
                exc = retry_exc

        if adapter._rich_rejected(exc, "sendRichMessage", "MarkdownV2"):
            return None, None
        retry_after = getattr(exc, "retry_after", None)
        if retry_after is None:
            m = re.search(r"retry\s+(?:in\s+)?(\d+)", str(exc).lower(), re.IGNORECASE)
            if m:
                retry_after = float(m.group(1))
        return adapter._rich_transient_result(exc, "sendRichMessage", retry_after=retry_after), None


async def edit_rich_api(
    adapter: Any,
    chat_id: str,
    message_id: str,
    content: str,
    metadata: Optional[dict[str, Any]] = None,
    *,
    reply_markup: Any = None,
    keep_markup: bool = False,
    existing_markup: Any = None,
    record_sent: bool = True,
) -> Optional[SendResult]:
    """Edit a Telegram message in place via ``editMessageText`` + ``rich_message``.
    Returns ``None`` on permanent/capability rejection so callers fall back cleanly."""
    mod = _adapter_mod(adapter)
    _TEXT_SEND_DEADLINE, _await_with_thread_deadline = mod._TEXT_SEND_DEADLINE, mod._await_with_thread_deadline

    payload = {**adapter._rich_payload_base(chat_id, content), "message_id": int(message_id)}
    if reply_markup is not None:
        payload["reply_markup"] = serialize_reply_markup(reply_markup)
    elif keep_markup and existing_markup is not None:
        payload["reply_markup"] = serialize_reply_markup(existing_markup)

    try:
        await _await_with_thread_deadline(
            adapter._bot.do_api_request("editMessageText", api_kwargs=payload),
            timeout=_TEXT_SEND_DEADLINE, label="telegram-send", dump_on_blocked_loop=False,
        )
    except Exception as exc:  # health: allow BLE001 -- Bot API / mock transport boundary classifies every failure kind
        if "not modified" in str(exc).lower():
            if adapter._is_rich_fallback_error(exc) and adapter._is_rich_capability_error(exc):
                adapter._rich_send_disabled = True
            return SendResult(success=True, message_id=str(message_id))
        if adapter._rich_rejected(exc, "rich editMessageText", "MarkdownV2 edit"):
            return None
        return adapter._rich_transient_result(exc, "rich editMessageText")
    if record_sent:
        await adapter._record_sent_text(chat_id, message_id, content)
    return SendResult(success=True, message_id=str(message_id))


def _concrete_id(val: Any) -> Optional[str]:
    if isinstance(val, int):
        return str(val)
    if isinstance(val, str) and val.strip() and val.lstrip("-").isdigit():
        return val
    return None


async def send_prompt_rich_or_legacy(
    adapter: Any,
    what: str,
    chat_id: str,
    metadata: Optional[dict[str, Any]],
    *,
    rich_md: str,
    keyboard: Any,
    on_sent: Optional[Callable[[Any], None]],
    legacy_text: str,
    legacy_parse_mode: Any,
    thread_id: Optional[str] = None,
    reply_to_mode: Optional[str] = None,
    prompt_body: Optional[str] = None,
    prompt_deadline: str = "",
) -> SendResult:
    """Send an interactive control prompt via ``sendRichMessage`` first, falling back to legacy
    ``sendMessage`` (MarkdownV2/HTML) when rich delivery is disabled, unsuited, or declined."""
    _redact_telegram_error_text = _adapter_mod(adapter)._redact_telegram_error_text

    if not adapter._bot:
        return SendResult(success=False, error="Not connected")
    if adapter._rich_transport_available() and adapter._rich_content_ok(rich_md):
        rich_result, norm_msg = await send_rich_api(
            adapter, chat_id, rich_md, metadata=metadata, reply_markup=keyboard,
            thread_id=thread_id, reply_to_mode=reply_to_mode, use_control_routing=True,
        )
        if rich_result is not None:
            if rich_result.success:
                if on_sent is not None and norm_msg is not None:
                    on_sent(norm_msg)
                if rich_result.message_id is not None:
                    remember_prompt_body(
                        adapter, chat_id, rich_result.message_id,
                        prompt_body if prompt_body is not None else rich_md, deadline=prompt_deadline,
                    )
            return rich_result
    try:
        rendered_legacy = legacy_text
        if getattr(adapter, "_custom_emojis_enabled", False) and legacy_parse_mode == _tg_parse_mode(adapter, "HTML", allow_string=True):
            from plugins.platforms.telegram.custom_emojis import apply_custom_emojis_html
            rendered_legacy = apply_custom_emojis_html(rendered_legacy)
        msg = await adapter._send_control_message(
            chat_id, rendered_legacy, parse_mode=legacy_parse_mode,
            reply_markup=keyboard, thread_id=thread_id, metadata=metadata, reply_to_mode=reply_to_mode,
        )
        if on_sent is not None:
            on_sent(msg)
        return SendResult(success=True, message_id=str(msg.message_id))
    except Exception as exc:  # health: allow BLE001 -- control prompt delivery surface logs and reports failure
        logger.warning("[%s] %s failed: %s", adapter.name, what, _redact_telegram_error_text(exc))
        return SendResult(success=False, error=_redact_telegram_error_text(exc))


async def edit_query_rich_or_legacy(
    adapter: Any,
    query: Any,
    rich_md: str,
    *,
    reply_markup: Any = None,
    keep_markup: bool = False,
    legacy_text: Optional[str] = None,
    legacy_parse_mode: Any = None,
    plain_text: Optional[str] = None,
    suppress_errors: bool = True,
    on_rich_fallback_exc: Optional[Callable[[Exception], None]] = None,
) -> bool:
    """Edit a CallbackQuery message via Bot API ``editMessageText`` + ``rich_message``, falling back
    to ``query.edit_message_text`` when rich is disabled/declined."""
    _redact_telegram_error_text = _adapter_mod(adapter)._redact_telegram_error_text
    mdv2_mode = _tg_parse_mode(adapter, "MARKDOWN_V2", allow_string=True)

    msg = getattr(query, "message", None)
    chat_id = _concrete_id(getattr(msg, "chat_id", None))
    message_id = _concrete_id(getattr(msg, "message_id", None))
    if (
        chat_id is not None and message_id is not None
        and getattr(adapter, "_bot", None) is not None
        and adapter._rich_transport_available()
        and adapter._rich_content_ok(rich_md)
    ):
        existing_markup = getattr(msg, "reply_markup", None) if keep_markup else None
        res = await edit_rich_api(
            adapter, chat_id, message_id, rich_md,
            reply_markup=reply_markup, keep_markup=keep_markup, existing_markup=existing_markup,
        )
        if res is not None:
            if res.success:
                if reply_markup is not None or keep_markup:
                    remember_prompt_body(adapter, chat_id, message_id, rich_md)
                return True
            if suppress_errors:
                logger.debug("[%s] rich callback edit failed: %s", getattr(adapter, "name", "Telegram"), res.error)
                return False
            if on_rich_fallback_exc is not None:
                on_rich_fallback_exc(RuntimeError(res.error or "rich edit failed"))
            return False

    markup_kw: dict[str, Any] = {} if keep_markup else {"reply_markup": reply_markup}
    raw_legacy = rich_md if legacy_text is None else legacy_text
    if legacy_parse_mode is not None and legacy_parse_mode == mdv2_mode:
        formatted = adapter.format_message(raw_legacy)
        try:
            await query.edit_message_text(text=formatted, parse_mode=mdv2_mode, **markup_kw)
            return True
        except Exception as exc:  # health: allow BLE001 -- legacy fallback boundary tries plain text next
            if plain_text is not None:
                with contextlib.suppress(Exception):
                    await query.edit_message_text(text=plain_text, parse_mode=None, **markup_kw)
                    return True
            if not suppress_errors:
                raise
            logger.warning("[%s] callback MarkdownV2 edit failed: %s", getattr(adapter, "name", "Telegram"), _redact_telegram_error_text(exc))
            return False
    try:
        rendered_legacy = raw_legacy
        if getattr(adapter, "_custom_emojis_enabled", False) and legacy_parse_mode == _tg_parse_mode(adapter, "HTML", allow_string=True):
            from plugins.platforms.telegram.custom_emojis import apply_custom_emojis_html
            rendered_legacy = apply_custom_emojis_html(rendered_legacy)
        kwargs: dict[str, Any] = {"text": rendered_legacy, **markup_kw}
        if legacy_parse_mode is not None:
            kwargs["parse_mode"] = legacy_parse_mode
        await query.edit_message_text(**kwargs)
        return True
    except Exception as exc:  # health: allow BLE001 -- optional legacy UI edit guard
        if not suppress_errors:
            raise
        logger.debug("[%s] callback legacy edit failed: %s", getattr(adapter, "name", "Telegram"), _redact_telegram_error_text(exc))
        return False


async def send_rich_or_legacy_followup(
    adapter: Any,
    chat_id: str,
    text_md: str,
    *,
    reply_to: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
    thread_id: Optional[str] = None,
    reply_to_mode: Optional[str] = None,
    parse_mode_fallback: Any = None,
) -> SendResult:
    """Send an auxiliary message (notice, slash-confirm output, expired callback note, topic seed)
    through ``sendRichMessage`` when available, falling back to MarkdownV2 / plain ``sendMessage``."""
    _redact_telegram_error_text = _adapter_mod(adapter)._redact_telegram_error_text
    mdv2_mode = _tg_parse_mode(adapter, "MARKDOWN_V2", allow_string=True)

    if not getattr(adapter, "_bot", None):
        return SendResult(success=False, error="Not connected")
    if adapter._rich_transport_available() and adapter._rich_content_ok(text_md):
        rich_result, _ = await send_rich_api(
            adapter, chat_id, text_md, reply_to=reply_to, metadata=metadata,
            thread_id=thread_id, reply_to_mode=reply_to_mode, use_control_routing=True,
        )
        if rich_result is not None:
            return rich_result
    try:
        mode = mdv2_mode if parse_mode_fallback == "mdv2" else parse_mode_fallback
        body = adapter.format_message(text_md) if (mode is not None and mode == mdv2_mode) else text_md
        msg = await adapter._send_control_message(
            chat_id, body, parse_mode=mode, reply_markup=None,
            thread_id=thread_id, metadata={**(metadata or {}), **({"reply_to_message_id": reply_to} if reply_to else {})},
            reply_to_mode=reply_to_mode,
        )
        return SendResult(success=True, message_id=str(getattr(msg, "message_id", "") or ""))
    except Exception as exc:  # health: allow BLE001 -- auxiliary send surface logs and returns SendResult
        logger.warning("[%s] auxiliary Telegram send failed: %s", getattr(adapter, "name", "Telegram"), _redact_telegram_error_text(exc))
        return SendResult(success=False, error=_redact_telegram_error_text(exc))


async def send_update_prompt_card(
    adapter: Any, chat_id: str, prompt: str, default: str = "", metadata: Optional[dict[str, Any]] = None,
) -> SendResult:
    mod = _adapter_mod(adapter)
    prompt_id_counter, t = mod.prompt_id_counter, mod.t
    InlineKeyboardButton, InlineKeyboardMarkup = _tg_buttons(adapter)
    default_hint = t("platform.telegram.prompt.default_hint", default=default) if default else ""
    default_hint_rich = t("platform.telegram.prompt.default_hint", default=escape_rich_inline(default)) if default else ""
    header = t("platform.telegram.prompt.update_header")
    rich_md = f"☤ **{escape_rich_inline(header)}**\n\n{escape_rich_inline(prompt)}{default_hint_rich}"
    legacy_text = adapter.format_message(f"☤ *{header}*\n\n{prompt}{default_hint}")
    if not hasattr(adapter, "_update_prompt_counter"):
        adapter._update_prompt_counter = prompt_id_counter()
    prompt_id = next(adapter._update_prompt_counter)
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton(t("platform.telegram.prompt.affirm"), callback_data=f"update_prompt:y:{prompt_id}"),
        InlineKeyboardButton(t("platform.telegram.prompt.negate"), callback_data=f"update_prompt:n:{prompt_id}")]])
    adapter._update_prompt_id = str(prompt_id)
    return await send_prompt_rich_or_legacy(
        adapter, "send_update_prompt", chat_id, metadata, rich_md=rich_md, keyboard=keyboard, on_sent=None,
        legacy_text=legacy_text, legacy_parse_mode=_tg_parse_mode(adapter, "MARKDOWN_V2", allow_string=True),
        thread_id=adapter._metadata_thread_id(metadata), reply_to_mode=adapter._reply_to_mode)


async def send_exec_approval_card(adapter: Any, prompt: Any) -> SendResult:
    prompt_id_counter = _adapter_mod(adapter).prompt_id_counter
    InlineKeyboardButton, InlineKeyboardMarkup = _tg_buttons(adapter)
    if not hasattr(adapter, "_approval_counter"):
        adapter._approval_counter = prompt_id_counter()
    approval_id = next(adapter._approval_counter)
    buttons = [InlineKeyboardButton(label, callback_data=f"ea:{choice}:{approval_id}")
               for label, choice, _ in prompt.actions]
    keyboard = InlineKeyboardMarkup(adapter._rows_of_two(buttons))

    def on_sent(_msg):
        adapter._approval_state[approval_id] = prompt.session_key
        if prompt.request_id:
            adapter._approval_request_ids[approval_id] = prompt.request_id

    use_rich = adapter._rich_transport_available()
    legacy_html = format_exec_approval_html(adapter, prompt) if use_rich else prompt.text
    deadline = adapter._ea_deadline_line()
    return await send_prompt_rich_or_legacy(
        adapter, "send_exec_approval", prompt.chat_id, prompt.metadata,
        rich_md=prompt.text if use_rich else legacy_html, keyboard=keyboard, on_sent=on_sent,
        legacy_text=legacy_html, legacy_parse_mode=_tg_parse_mode(adapter, "HTML", allow_string=True),
        thread_id=adapter._metadata_thread_id(prompt.metadata), reply_to_mode=adapter._reply_to_mode,
        prompt_body=prompt.text.replace(deadline, "") if use_rich else "", prompt_deadline=deadline)


async def send_slash_confirm_card(
    adapter: Any, chat_id: str, title: str, message: str, session_key: str, confirm_id: str,
    metadata: Optional[dict[str, Any]] = None,
) -> SendResult:
    mod = _adapter_mod(adapter)
    t, utf16_len = mod.t, mod.utf16_len
    InlineKeyboardButton, InlineKeyboardMarkup = _tg_buttons(adapter)
    keyboard = InlineKeyboardMarkup([
        [InlineKeyboardButton(t("platform.telegram.slash_confirm.approve_once"), callback_data=f"sc:once:{confirm_id}"),
         InlineKeyboardButton(t("platform.telegram.slash_confirm.always_approve"), callback_data=f"sc:always:{confirm_id}")],
        [InlineKeyboardButton(t("platform.telegram.slash_confirm.cancel"), callback_data=f"sc:cancel:{confirm_id}")]])
    first_line = message.splitlines()[0] if message else ""
    rich_src = f"**{escape_rich_inline(title)}**\n\n{message}" if title and title not in first_line else message
    rich_md = adapter._ea_fit(rich_src, adapter.RICH_MESSAGE_MAX_CHARS - 16, escape=lambda s: s)
    legacy_md = adapter.format_message(adapter._ea_fit(
        message, adapter.MAX_MESSAGE_LENGTH - utf16_len(adapter.format_message("...")), escape=adapter.format_message))
    return await send_prompt_rich_or_legacy(
        adapter, "send_slash_confirm", chat_id, metadata, rich_md=rich_md, keyboard=keyboard,
        on_sent=lambda _msg: adapter._slash_confirm_state.__setitem__(confirm_id, session_key),
        legacy_text=legacy_md, legacy_parse_mode=_tg_parse_mode(adapter, "MARKDOWN_V2", allow_string=True),
        thread_id=adapter._metadata_thread_id(metadata), reply_to_mode=adapter._reply_to_mode)


async def send_clarify_card(
    adapter: Any, chat_id: str, question: str, choices: Optional[list], clarify_id: str, session_key: str,
    metadata: Optional[dict[str, Any]] = None,
) -> SendResult:
    mod = _adapter_mod(adapter)
    ClarifyPrompt, t, _redact_telegram_error_text = mod.ClarifyPrompt, mod.t, mod._redact_telegram_error_text
    from plugins.platforms.telegram.telegram_clarify_multi import pending_multi_entry
    from plugins.platforms.telegram.telegram_clarify_ui import (
        bot_supports_inline, build_clarify_legacy_keyboard, build_clarify_rich_card, remember_clarify_meta,
    )

    if not getattr(adapter, "_bot", None):
        return SendResult(success=False, error="Not connected")

    is_multi = bool(choices and pending_multi_entry(clarify_id) is not None)
    multi_hint = t("platform.telegram.prompt.multi_hint") if is_multi else ""
    multi_html = f"\n\n<i>{_html.escape(multi_hint)}</i>" if multi_hint else ""
    thread_id = adapter._metadata_thread_id(metadata)

    # Prefer switch_inline_query_current_chat when inline mode is supported (or unknown in mocks).
    # If getMe previously reported False, refresh once (within TTL) in case /setinline was turned on.
    supports_inline = bot_supports_inline(adapter)
    if supports_inline is False and callable(getattr(adapter, "_refresh_bot_identity", None)):
        with contextlib.suppress(Exception):
            await adapter._refresh_bot_identity(force=False)
        supports_inline = bot_supports_inline(adapter)
    use_inline = supports_inline is not False

    rich_base, rich_md = build_clarify_rich_card(
        adapter, clarify_id, question, choices,
        multi_select=is_multi, selected=set(), multi_hint=multi_hint, use_inline=use_inline,
    )

    if adapter._rich_transport_available() and adapter._rich_content_ok(rich_md):
        used_inline = use_inline
        rich_result, norm_msg = await send_rich_api(
            adapter, chat_id, rich_md, metadata=metadata, reply_markup=None,
            thread_id=thread_id, use_control_routing=True,
        )
        # If Telegram declined switch_inline_query_current_chat (e.g. inline disabled or unsupported chat),
        # retry Rich once with a callback_data "Other" button still centered inside <tg-button-row>.
        if rich_result is None and use_inline:
            used_inline = False
            rich_base, rich_md_cb = build_clarify_rich_card(
                adapter, clarify_id, question, choices,
                multi_select=is_multi, selected=set(), multi_hint=multi_hint, use_inline=False,
            )
            if adapter._rich_content_ok(rich_md_cb):
                rich_result, norm_msg = await send_rich_api(
                    adapter, chat_id, rich_md_cb, metadata=metadata, reply_markup=None,
                    thread_id=thread_id, use_control_routing=True,
                )
        if rich_result is not None:
            if rich_result.success:
                remember_clarify_body(adapter, clarify_id, rich_base)
                remember_clarify_meta(
                    adapter, clarify_id, question=question, choices=choices,
                    multi_select=is_multi, multi_hint=multi_hint, use_inline=used_inline,
                )
                if norm_msg is not None:
                    adapter._clarify_state.__setitem__(
                        clarify_id, ClarifyPrompt.from_sent(session_key, norm_msg, is_rich=True),
                    )
                if rich_result.message_id is not None:
                    remember_prompt_body(adapter, chat_id, rich_result.message_id, rich_base)
            return rich_result

    # Legacy HTML + InlineKeyboardMarkup fallback when Rich Messages are disabled or declined.
    legacy_html = format_clarify_html(question, choices, multi_hint_html=multi_html)
    if getattr(adapter, "_custom_emojis_enabled", False):
        from plugins.platforms.telegram.custom_emojis import apply_custom_emojis_html
        legacy_html = apply_custom_emojis_html(legacy_html)
    legacy_mode = _tg_parse_mode(adapter, "HTML", allow_string=True)
    used_inline = use_inline
    keyboard = build_clarify_legacy_keyboard(
        adapter, clarify_id, choices, multi_select=is_multi, selected=set(), use_inline=used_inline,
    )
    try:
        msg = await adapter._send_control_message(
            chat_id, legacy_html, parse_mode=legacy_mode,
            reply_markup=keyboard, thread_id=thread_id, metadata=metadata,
        )
    except Exception as exc:  # health: allow BLE001 -- control prompt delivery fallback
        if used_inline and adapter._is_bad_request_error(exc):
            used_inline = False
            keyboard = build_clarify_legacy_keyboard(
                adapter, clarify_id, choices, multi_select=is_multi, selected=set(), use_inline=False,
            )
            try:
                msg = await adapter._send_control_message(
                    chat_id, legacy_html, parse_mode=legacy_mode,
                    reply_markup=keyboard, thread_id=thread_id, metadata=metadata,
                )
            except Exception as retry_exc:
                logger.warning("[%s] send_clarify failed: %s", adapter.name, _redact_telegram_error_text(retry_exc))
                return SendResult(success=False, error=_redact_telegram_error_text(retry_exc))
        else:
            logger.warning("[%s] send_clarify failed: %s", adapter.name, _redact_telegram_error_text(exc))
            return SendResult(success=False, error=_redact_telegram_error_text(exc))
    remember_clarify_body(adapter, clarify_id, rich_base)
    remember_clarify_meta(
        adapter, clarify_id, question=question, choices=choices,
        multi_select=is_multi, multi_hint=multi_hint, use_inline=used_inline,
    )
    adapter._clarify_state.__setitem__(clarify_id, ClarifyPrompt.from_sent(session_key, msg, is_rich=False))
    return SendResult(success=True, message_id=str(msg.message_id))


async def send_model_picker_card(
    adapter: Any, chat_id: str, providers: list, current_model: str, current_provider: str, session_key: str,
    on_model_selected: Any, metadata: Optional[dict[str, Any]] = None,
) -> SendResult:
    t = _adapter_mod(adapter).t
    keyboard, provider_page_info = adapter._build_provider_keyboard(providers, 0)
    provider_label = adapter._provider_get_label()(current_provider)
    rich_md = format_picker_providers_rich(
        t("platform.telegram.picker.title"), current_model, t("platform.telegram.picker.unknown_model"),
        t("platform.telegram.picker.current_model", model="{model}"),
        t("platform.telegram.picker.provider_label", provider="{provider}"),
        provider_label, t("platform.telegram.picker.select_provider"), provider_page_info)
    legacy_text = adapter.format_message(adapter._provider_list_text(current_model, provider_label, provider_page_info))

    def _remember(msg):
        adapter._model_picker_state[str(chat_id)] = {
            "msg_id": msg.message_id, "providers": providers, "session_key": session_key,
            "on_model_selected": on_model_selected, "current_model": current_model,
            "current_provider": current_provider, "provider_page": 0}

    return await send_prompt_rich_or_legacy(
        adapter, "send_model_picker", chat_id, metadata, rich_md=rich_md, keyboard=keyboard, on_sent=_remember,
        legacy_text=legacy_text, legacy_parse_mode=_tg_parse_mode(adapter, "MARKDOWN_V2", allow_string=True),
        thread_id=metadata.get("thread_id") if metadata else None, reply_to_mode=adapter._reply_to_mode)


async def send_choice_picker_card(
    adapter: Any, chat_id: str, title: str, choices: list, session_key: str, on_choice_selected: Any,
    metadata: Optional[dict[str, Any]] = None,
) -> SendResult:
    InlineKeyboardButton, InlineKeyboardMarkup = _tg_buttons(adapter)
    buttons = []
    for i, choice in enumerate(choices):
        label = str(choice.get("label") or choice.get("value") or "")
        if choice.get("is_current"):
            label = f"✓ {label}"
        buttons.append(InlineKeyboardButton(label, callback_data=f"cp:{i}"))
    if not buttons:
        return SendResult(success=False, error="No choices")
    keyboard = InlineKeyboardMarkup(adapter._rows_of_two(buttons))

    def _remember(msg):
        adapter._choice_picker_state[str(chat_id)] = {
            "msg_id": msg.message_id, "choices": choices, "session_key": session_key,
            "on_choice_selected": on_choice_selected}

    return await send_prompt_rich_or_legacy(
        adapter, "send_choice_picker", chat_id, metadata, rich_md=title, keyboard=keyboard, on_sent=_remember,
        legacy_text=adapter.format_message(title), legacy_parse_mode=_tg_parse_mode(adapter, "MARKDOWN_V2", allow_string=True),
        thread_id=metadata.get("thread_id") if metadata else None, reply_to_mode=adapter._reply_to_mode)


async def show_picker_models(adapter: Any, query: Any, state: dict, page: int) -> None:
    t = _adapter_mod(adapter).t
    models = state.get("model_list", [])
    state["model_page"] = page
    pname = state.get("selected_provider_name", "")
    provider_slug = state.get("selected_provider", "")
    provider = next((p for p in state["providers"] if p["slug"] == provider_slug), None)
    keyboard, page_info = adapter._build_model_keyboard(models, page, provider)
    total = provider.get("total_models", len(models)) if provider else len(models)
    shown = len(models)
    extra_more = t("platform.telegram.picker.more_available", count=str(total - shown)) if total > shown else ""
    plan_line = provider["plan_line"] if provider and provider.get("plan_line") else ""
    rich_md, mdv2_src = format_picker_models_texts(
        t("platform.telegram.picker.title"), pname, t("platform.telegram.picker.provider_label", provider="{provider}"),
        page_info, t("platform.telegram.picker.select_model"), plan_line, extra_more)
    await adapter._picker_edit(query, rich_md, keyboard, legacy_mdv2=mdv2_src)


async def notify_clarify_expired(adapter: Any, query: Any) -> None:
    mod = _adapter_mod(adapter)
    answer_callback, _toast, t = mod.answer_callback, mod._toast, mod.t
    with contextlib.suppress(Exception):
        await answer_callback(query, _toast("platform.telegram.prompt.expired_toast"))
    msg = getattr(query, "message", None)
    if query.data and ":" in str(query.data):
        drop_clarify_body(adapter, str(query.data).split(":", 2)[1])
    cached_body, _ = resolve_prompt_body(adapter, query)
    head = cached_body if cached_body.startswith("❓") else (f"❓ {cached_body}" if cached_body else "❓")
    expired = t("platform.telegram.prompt.expired_body")
    rich_md = f"{head}\n\n_{escape_rich_inline(expired)}_"
    legacy_html = f"❓ {_html.escape(getattr(msg, 'text', None) or '')}\n\n<i>{_html.escape(expired)}</i>"
    await edit_query_rich_or_legacy(
        adapter, query, rich_md, reply_markup=None, legacy_text=legacy_html,
        legacy_parse_mode=_tg_parse_mode(adapter, "HTML", allow_string=True),
    )


async def edit_rich_stream(
    adapter: Any, chat_id: str, message_id: str, content: str, *,
    finalize: bool, metadata: Optional[dict[str, Any]] = None,
) -> Optional[SendResult]:
    """Run Rich Bot API 10.1 stream finalization or interim preview edit in place.
    Returns ``None`` when Rich is unavailable, content is unsuited, or Telegram declined it."""
    from plugins.platforms.telegram.rich_parts import edit_rich_parts

    preview_key = (str(chat_id), str(message_id))
    if finalize:
        res = await edit_rich_parts(adapter, chat_id, message_id, content, metadata)
        if res is not None:
            adapter._last_overflow_preview.pop(preview_key, None)
        return res
    if (
        not adapter._rich_delivery_enabled()
        or getattr(adapter, "_rich_send_disabled", False)
        or not adapter._rich_content_ok(content, check_size=False)
    ):
        return None
    preview = content if adapter._content_fits_rich_limits(content) else truncate_rich_preview(adapter, content)
    if preview is None:
        return None
    saturated = not adapter._content_fits_rich_limits(content)
    if saturated and adapter._last_overflow_preview.get(preview_key) == preview:
        return SendResult(success=True, message_id=message_id)
    if not saturated:
        adapter._last_overflow_preview.pop(preview_key, None)
    res = await adapter._try_edit_rich(chat_id, message_id, preview, metadata=metadata)
    if res is not None and saturated and res.success:
        adapter._last_overflow_preview[preview_key] = preview
    return res

