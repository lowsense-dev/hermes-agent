"""Inbound message text the adapter facade reads: ``text_link`` expansion and ``rich_message`` blocks.

A rich-text hyperlink arrives as visible anchor text plus a ``text_link`` entity carrying the
URL; the model only ever sees the anchor unless the URL is inlined (#31071). Long multi-paragraph
messages can instead arrive with an empty ``text`` and their content in ``rich_message.blocks``.
"""

from __future__ import annotations

import html as _html
import re
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any


# Real clients nest a handful of levels; content deeper than this is dropped so a hostile payload
# (valid JSON thousands of levels deep) cannot hit the recursion limit and drop the whole update.
_MAX_RICH_DEPTH = 64
_CODE_TYPES = frozenset({"code", "pre"})
# A rich link label is a text_link, not a bot_command or mention. Only the
# entity-synthesis view masks it; the agent-visible text keeps its anchor.
_ADDRESSING_MASK_TYPES = _CODE_TYPES | frozenset({"url", "link", "text_link"})
# Stands in for skipped code: leading content like the code in plain text, never whitespace, a separator or a handle.
_CODE_PLACEHOLDER = "\ufffc"


def _rich_inline(value: Any, depth: int = 0, skip_code: bool = False, urls: bool = True) -> str:
    """Plain text of a rich ``text`` value: a string, a list of runs, or a span dict (bold, link…)
    whose content sits in ``text`` or ``children``, falling back to a link's ``url``, a math
    ``expression`` or a custom emoji's ``alternative_text``. ``skip_code`` masks ``code``/``pre`` and linked-label spans with a placeholder;
    ``urls`` inlines a hidden link's URL after its anchor."""
    if depth > _MAX_RICH_DEPTH:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_rich_inline(part, depth + 1, skip_code, urls) for part in value)
    if isinstance(value, Mapping):
        if skip_code and value.get("type") in _ADDRESSING_MASK_TYPES:
            return _CODE_PLACEHOLDER
        for key in ("text", "children"):
            if value.get(key) is not None:
                text = _rich_inline(value[key], depth + 1, skip_code, urls)
                # A hidden link keeps its URL, as ``expand_link_entities`` inlines a ``text_link``; the
                # addressing views leave it out so ``?u=@bot`` in a URL cannot wake the bot.
                url = value.get("url") if urls else None
                return f"{text} ({url})" if isinstance(url, str) and url and url != text else text
        return str(value.get("url") or value.get("expression") or value.get("alternative_text") or "")
    return ""


def _rich_lines(blocks: Any, prefix: str = "", depth: int = 0, skip_code: bool = False, urls: bool = True) -> list[str]:
    """One line per paragraph-like block (``details`` summary and math included) and per table row; a
    list item's ``label`` (bullet/number) prefixes its first line."""
    lines: list[str] = []
    if depth > _MAX_RICH_DEPTH:
        return lines
    for block in blocks if isinstance(blocks, list) else []:
        if not isinstance(block, Mapping):
            continue
        if skip_code and block.get("type") in _ADDRESSING_MASK_TYPES:
            lines.append(prefix + _CODE_PLACEHOLDER)
            prefix = ""
            continue
        for key in ("text", "summary", "expression"):  # paragraph-like, details summary, math block
            if key in block:
                lines.append(prefix + _rich_inline(block[key], skip_code=skip_code, urls=urls))
                prefix = ""
        cells, items = block.get("cells"), block.get("items")
        for row in cells if isinstance(cells, list) else []:  # table: one line per row
            if isinstance(row, list):
                lines.append(" | ".join(_rich_inline(c.get("text"), skip_code=skip_code, urls=urls)
                                        for c in row if isinstance(c, Mapping)))
        for item in items if isinstance(items, list) else []:
            if isinstance(item, Mapping):
                label = str(item.get("label") or "-")
                lines += _rich_lines(item.get("blocks") or [item], f"{label} ", depth + 1, skip_code, urls)
        if block.get("blocks"):
            lines += _rich_lines(block["blocks"], prefix, depth + 1, skip_code, urls)
    return lines


def rich_message_text(message: Any, skip_code: bool = False, urls: bool | None = None) -> str:
    """Flattened text of a ``rich_message`` payload ("" when there is none), for inbound messages and
    the replied-to message alike; ``skip_code`` masks ``code``/``pre`` and linked-label spans with a placeholder, ``urls`` (default: not
    ``skip_code``) inlines hidden link URLs. PTB keeps the Bot API field in ``api_kwargs``, a
    ``mappingproxy`` (not a ``dict``), when it has no attribute for it."""
    rich = getattr(message, "rich_message", None)
    if rich is None and isinstance(kwargs := getattr(message, "api_kwargs", None), Mapping):
        rich = kwargs.get("rich_message")
    if not isinstance(rich, Mapping):
        return ""
    return "\n".join(_rich_lines(rich.get("blocks"), skip_code=skip_code,
                                 urls=not skip_code if urls is None else urls)).strip()


# What Telegram itself marks as a mention / bot command in plain text; a rich-only message carries no entities.
_RICH_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_`/])@[A-Za-z0-9_]{2,31}\b")
_RICH_COMMAND_RE = re.compile(r"(?<!\S)/[A-Za-z0-9_]{1,64}(?:@[A-Za-z0-9_]{2,32})?(?![A-Za-z0-9_@/\\])")


def _rich_addressing_entities(text: str) -> list[SimpleNamespace]:
    found = [SimpleNamespace(type=etype, offset=_utf16_length(text[:m.start()]), length=_utf16_length(m.group()))
             for etype, pattern in (("bot_command", _RICH_COMMAND_RE), ("mention", _RICH_MENTION_RE))
             for m in pattern.finditer(text)]
    return sorted(found, key=lambda entity: entity.offset)


def addressing_sources(message: Any) -> list[tuple[str, list]]:
    """``(text, entities)`` every mention / command / addressee check reads: the text and the caption, or for a
    text-less ``rich_message`` its blocks with code and linked labels as placeholders and hidden URLs left out, carrying the
    ``mention``/``bot_command`` entities Telegram would have sent for that text as plain text (#151730)."""
    text, caption = getattr(message, "text", None) or "", getattr(message, "caption", None) or ""
    sources = [(text, getattr(message, "entities", None) or []), (caption, getattr(message, "caption_entities", None) or [])]
    if not text and not caption:
        rich = rich_message_text(message, skip_code=True)
        sources.append((rich, _rich_addressing_entities(rich)))
    return sources


def addressing_text(message: Any) -> str:
    """The text wake-word patterns and the group ``?``/``/`` reply rules read: text, caption, else the rich
    blocks with code kept and hidden link URLs left out (a link to ``chompy.example.com`` is not a wake word)."""
    return (getattr(message, "text", None) or getattr(message, "caption", None)
            or rich_message_text(message, urls=False))


def rich_message_filter(filters: Any) -> Any:
    """A PTB message filter matching a text-less, attachment-less message that carries ``rich_message``
    content (a caption-less photo with rich content stays with the media handler)."""
    class _RichMessage(filters.MessageFilter):
        def filter(self, message: Any) -> bool:
            return (not getattr(message, "text", None) and not getattr(message, "effective_attachment", None)
                    and bool(rich_message_text(message)))
    return _RichMessage(name="rich_message")


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _code_point_index(text: str, utf16_offset: int) -> int | None:
    """Python index for a UTF-16 code-unit offset; None when it splits a surrogate pair."""
    try:
        return len(text.encode("utf-16-le")[: utf16_offset * 2].decode("utf-16-le"))
    except UnicodeDecodeError:
        return None


def expand_link_entities(message: Any) -> str:
    """Message text (or caption) with every hidden ``text_link`` URL inlined after its anchor.

    Entity offsets are UTF-16 code units (emoji before the anchor count twice), so they are mapped
    to code-point indices before slicing. Malformed entities are skipped; an anchor that already
    reads as its own URL, or text already carrying the inline form, is left untouched.
    """
    text = getattr(message, "text", None)
    if text:
        entities = getattr(message, "entities", None) or []
    else:
        text = getattr(message, "caption", None) or ""
        entities = getattr(message, "caption_entities", None) or []
    if not text:
        return rich_message_text(message)
    if not entities:
        return text

    utf16_length = _utf16_length(text)
    links: list[tuple[int, int, str]] = []
    for entity in entities:
        entity_type = str(getattr(entity, "type", "")).split(".")[-1].lower()
        raw_url = getattr(entity, "url", None)
        url = raw_url.strip() if isinstance(raw_url, str) else ""
        if entity_type != "text_link" or not url:
            continue
        try:
            offset = int(getattr(entity, "offset", -1))
            length = int(getattr(entity, "length", 0))
        except (TypeError, ValueError):
            continue
        if offset < 0 or length <= 0 or offset + length > utf16_length:
            continue
        start, end = _code_point_index(text, offset), _code_point_index(text, offset + length)
        if start is None or end is None or end <= start:
            continue
        if text[start:end].strip() == url:
            continue
        links.append((start, end, url))

    expanded = text
    for _start, end, url in sorted(links, reverse=True):
        inline = f" ({url})"
        if expanded[end:].startswith(inline):
            continue
        expanded = f"{expanded[:end]}{inline}{expanded[end:]}"
    return expanded


# The cron delivery header (``cron.wrap_response``); gateway/inbound_reply_context.py frames a
# reply whose quote starts with it as a past report.
_CRON_DELIVERY_PREFIX = "Cronjob Response: "


def expand_quote_link_entities(quote: Any, replied: Any) -> str:
    """A native partial quote, links inlined, led by the delivery's header line when the
    replied-to message is a wrapped cron delivery: a selected line ("Deploy prod now") must keep
    reading as part of a past report, not as the user's own request (#26714)."""
    text = _expand_quote_links(quote, replied)
    source = getattr(replied, "text", None) or getattr(replied, "caption", None) or ""
    if (text and isinstance(source, str) and source.startswith(_CRON_DELIVERY_PREFIX)
            and not text.startswith(_CRON_DELIVERY_PREFIX)):
        return f"{source.splitlines()[0]}\n…\n{text}"
    return text


def _expand_quote_links(quote: Any, replied: Any) -> str:
    """A native partial quote's text with the replied-to message's hidden links inlined.

    Telegram keeps only formatting entities in a quote, never ``text_link``, so the links are
    taken from the replied-to message. ``position`` is approximate, so they are only mapped when
    the replied-to text at that position is exactly the quote; otherwise the quote is unchanged.
    """
    text = getattr(quote, "text", None)
    source = getattr(replied, "text", None)
    if not text or not isinstance(text, str):
        return text
    if source:
        entities = getattr(replied, "entities", None) or []
    else:
        source = getattr(replied, "caption", None) or ""
        entities = getattr(replied, "caption_entities", None) or []
    if not isinstance(source, str):
        return text
    try:
        position = int(getattr(quote, "position", -1))
    except (TypeError, ValueError):
        return text
    start = _code_point_index(source, position) if 0 <= position <= _utf16_length(source) else None
    if not entities or start is None or source[start : start + len(text)] != text:
        return text
    quote_end = position + _utf16_length(text)
    shifted = []
    for entity in entities:
        try:
            offset, length = int(getattr(entity, "offset", -1)), int(getattr(entity, "length", 0))
        except (TypeError, ValueError):
            continue
        if position <= offset and offset + length <= quote_end:
            shifted.append(SimpleNamespace(
                type=getattr(entity, "type", ""), offset=offset - position, length=length,
                url=getattr(entity, "url", None)))
    return expand_link_entities(SimpleNamespace(text=text, entities=shifted))


# Formatting entities rendered as raw Telegram HTML tags for the LLM so it can see user styling
# (bold, italic, spoiler, code, quotes, hidden links, custom emojis, timestamps).
_INBOUND_HTML_ENTITY_TYPES = frozenset({
    "bold", "italic", "underline", "strikethrough", "spoiler",
    "code", "pre", "blockquote", "expandable_blockquote",
    "text_link", "text_mention", "custom_emoji", "date_time",
})


def _entity_html_tags(entity: Any) -> tuple[str, str] | None:
    etype = str(getattr(entity, "type", "")).split(".")[-1].lower()
    if etype == "bold":
        return "<b>", "</b>"
    if etype == "italic":
        return "<i>", "</i>"
    if etype == "underline":
        return "<u>", "</u>"
    if etype == "strikethrough":
        return "<s>", "</s>"
    if etype == "spoiler":
        return "<tg-spoiler>", "</tg-spoiler>"
    if etype == "code":
        return "<code>", "</code>"
    if etype == "pre":
        lang = str(getattr(entity, "language", "") or "").strip()
        if lang:
            return f'<pre><code class="language-{_html.escape(lang, quote=True)}">', "</code></pre>"
        return "<pre>", "</pre>"
    if etype == "blockquote":
        return "<blockquote>", "</blockquote>"
    if etype == "expandable_blockquote":
        return "<blockquote expandable>", "</blockquote>"
    if etype == "text_link":
        raw_url = getattr(entity, "url", None)
        url = raw_url.strip() if isinstance(raw_url, str) else ""
        if url:
            return f'<a href="{_html.escape(url, quote=True)}">', "</a>"
        return None
    if etype == "text_mention":
        user = getattr(entity, "user", None)
        uid = getattr(user, "id", None) if user is not None else None
        if uid is not None:
            return f'<a href="tg://user?id={uid}">', "</a>"
        return None
    if etype == "custom_emoji":
        cid = str(getattr(entity, "custom_emoji_id", "") or "").strip()
        if cid:
            return f'<tg-emoji emoji-id="{_html.escape(cid, quote=True)}">', "</tg-emoji>"
        return None
    if etype == "date_time":
        unix_time = getattr(entity, "unix_time", None)
        if isinstance(unix_time, int):
            fmt = str(getattr(entity, "date_time_format", "") or "").strip()
            fmt_attr = f' format="{_html.escape(fmt, quote=True)}"' if fmt else ""
            return f'<tg-time unix="{unix_time}"{fmt_attr}>', "</tg-time>"
        return None
    return None


def _render_entities_as_html(text: str, entities: Any) -> str:
    """Render Telegram formatting/custom-emoji entities as raw HTML tags over *text*.

    Returns *text* untouched when no formatting entities are present, so plain messages incur zero
    escaping or noise. Nested and partially overlapping UTF-16 spans are balanced cleanly.
    """
    if not text or not entities:
        return text
    utf16_length = _utf16_length(text)
    spans: list[tuple[int, int, int, str, str]] = []
    for order, entity in enumerate(entities):
        tags = _entity_html_tags(entity)
        if tags is None:
            continue
        try:
            offset = int(getattr(entity, "offset", -1))
            length = int(getattr(entity, "length", 0))
        except (TypeError, ValueError):
            continue
        if offset < 0 or length <= 0 or offset + length > utf16_length:
            continue
        start = _code_point_index(text, offset)
        end = _code_point_index(text, offset + length)
        if start is None or end is None or end <= start:
            continue
        # Avoid wrapping an anchor that already literally equals its URL.
        etype = str(getattr(entity, "type", "")).split(".")[-1].lower()
        if etype == "text_link" and text[start:end].strip() == str(getattr(entity, "url", "") or "").strip():
            continue
        spans.append((start, end, order, tags[0], tags[1]))

    if not spans:
        return text

    starts_at: dict[int, list[tuple[int, int, int, str, str]]] = {}
    cuts: set[int] = {0, len(text)}
    for span in spans:
        starts_at.setdefault(span[0], []).append(span)
        cuts.add(span[0])
        cuts.add(span[1])
    for bucket in starts_at.values():
        bucket.sort(key=lambda sp: (-sp[1], sp[2]))

    boundaries = sorted(cuts)
    stack: list[tuple[int, int, int, str, str]] = []
    out: list[str] = []

    for idx, pos in enumerate(boundaries):
        # Close any spans ending here (temporarily unwinding inner overlapping spans cleanly).
        if any(sp[1] == pos for sp in stack):
            reopen: list[tuple[int, int, int, str, str]] = []
            while stack:
                top = stack.pop()
                out.append(top[4])
                if top[1] != pos:
                    reopen.append(top)
                if not any(sp[1] == pos for sp in stack):
                    break
            for sp in reversed(reopen):
                out.append(sp[3])
                stack.append(sp)

        # Open spans starting at pos (outer/longer first).
        for sp in starts_at.get(pos, ()):
            out.append(sp[3])
            stack.append(sp)

        if idx + 1 < len(boundaries):
            out.append(text[pos : boundaries[idx + 1]])

    while stack:
        out.append(stack.pop()[4])
    return "".join(out)


def _get_rich_message_dict(message: Any) -> Mapping | None:
    """Extract Bot API ``rich_message`` mapping from a PTB Message (``rich_message`` attr or ``api_kwargs``)."""
    if message is None:
        return None
    rich = getattr(message, "rich_message", None)
    if rich is None and isinstance(kwargs := getattr(message, "api_kwargs", None), Mapping):
        rich = kwargs.get("rich_message")
    if isinstance(rich, Mapping):
        return rich
    to_dict = getattr(rich, "to_dict", None)
    if callable(to_dict):
        try:
            res = to_dict()
            if isinstance(res, Mapping):
                return res
        except Exception:
            pass
    return None


def _rich_button_html(button: Any, depth: int = 0) -> str:
    if not isinstance(button, Mapping):
        return ""
    label = _rich_inline_html(button.get("text"), depth + 1)
    attrs: list[str] = []
    if button.get("callback_data") is not None:
        attrs.append('type="callback_data"')
        attrs.append(f'data="{_html.escape(str(button["callback_data"]), quote=True)}"')
    elif button.get("url") is not None:
        attrs.append('type="url"')
        attrs.append(f'url="{_html.escape(str(button["url"]), quote=True)}"')
    elif button.get("switch_inline_query_current_chat") is not None:
        attrs.append('type="switch_inline_query_current_chat"')
        attrs.append(f'query="{_html.escape(str(button["switch_inline_query_current_chat"]), quote=True)}"')
    elif button.get("switch_inline_query") is not None:
        attrs.append('type="switch_inline_query"')
        attrs.append(f'query="{_html.escape(str(button["switch_inline_query"]), quote=True)}"')
    elif isinstance(button.get("copy_text"), Mapping):
        attrs.append('type="copy_text"')
        attrs.append(f'text="{_html.escape(str(button["copy_text"].get("text") or ""), quote=True)}"')
    elif isinstance(button.get("web_app"), Mapping):
        attrs.append('type="web_app"')
        attrs.append(f'url="{_html.escape(str(button["web_app"].get("url") or ""), quote=True)}"')
    else:
        attrs.append('type="disabled"')
    style = str(button.get("style") or "").strip()
    if style:
        attrs.append(f'style="{_html.escape(style, quote=True)}"')
    return f'<tg-button {" ".join(attrs)}>{label}</tg-button>'


def _rich_inline_html(value: Any, depth: int = 0) -> str:
    """Render a Bot API ``RichText`` node to Telegram Rich HTML preserving all inline tags."""
    if depth > _MAX_RICH_DEPTH or value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_rich_inline_html(part, depth + 1) for part in value)
    if isinstance(value, Mapping):
        ntype = str(value.get("type") or "").lower()
        if ntype == "custom_emoji":
            cid = str(value.get("custom_emoji_id") or "").strip()
            alt = str(value.get("alternative_text") or value.get("text") or "")
            return f'<tg-emoji emoji-id="{_html.escape(cid, quote=True)}">{alt}</tg-emoji>' if cid else alt
        if ntype == "mathematical_expression":
            expr = str(value.get("expression") or "")
            return f"<tg-math>{expr}</tg-math>"
        if ntype == "anchor":
            name = str(value.get("name") or "")
            return f'<a name="{_html.escape(name, quote=True)}"></a>'
        if ntype == "button":
            return _rich_button_html(value.get("button"), depth + 1)
        inner = ""
        for key in ("text", "children"):
            if value.get(key) is not None:
                inner = _rich_inline_html(value[key], depth + 1)
                break
        if not inner:
            inner = str(value.get("url") or value.get("expression") or value.get("alternative_text") or "")
        tag_map = {
            "bold": ("<b>", "</b>"),
            "italic": ("<i>", "</i>"),
            "underline": ("<u>", "</u>"),
            "strikethrough": ("<s>", "</s>"),
            "spoiler": ("<tg-spoiler>", "</tg-spoiler>"),
            "code": ("<code>", "</code>"),
            "marked": ("<mark>", "</mark>"),
            "subscript": ("<sub>", "</sub>"),
            "superscript": ("<sup>", "</sup>"),
        }
        if ntype in tag_map:
            return f"{tag_map[ntype][0]}{inner}{tag_map[ntype][1]}"
        if ntype == "date_time":
            unix_time = value.get("unix_time")
            if isinstance(unix_time, int):
                fmt = str(value.get("date_time_format") or "").strip()
                fmt_attr = f' format="{_html.escape(fmt, quote=True)}"' if fmt else ""
                return f'<tg-time unix="{unix_time}"{fmt_attr}>{inner}</tg-time>'
            return inner
        if ntype in {"link", "text_link", "url"}:
            url = str(value.get("url") or "").strip()
            if url and inner.strip() != url:
                return f'<a href="{_html.escape(url, quote=True)}">{inner}</a>'
            return inner
        if ntype == "text_mention":
            user = value.get("user")
            uid = user.get("id") if isinstance(user, Mapping) else getattr(user, "id", None)
            if uid is not None:
                return f'<a href="tg://user?id={uid}">{inner}</a>'
            return inner
        if ntype == "email_address":
            addr = str(value.get("email_address") or "").strip()
            if addr and inner.strip() != addr:
                return f'<a href="mailto:{_html.escape(addr, quote=True)}">{inner}</a>'
            return inner
        if ntype == "phone_number":
            num = str(value.get("phone_number") or "").strip()
            if num and inner.strip() != num:
                return f'<a href="tel:{_html.escape(num, quote=True)}">{inner}</a>'
            return inner
        if ntype == "anchor_link":
            name = str(value.get("anchor_name") or "")
            return f'<a href="#{_html.escape(name, quote=True)}">{inner}</a>'
        if ntype == "reference":
            name = str(value.get("name") or "")
            return f'<tg-reference name="{_html.escape(name, quote=True)}">{inner}</tg-reference>'
        if ntype == "reference_link":
            name = str(value.get("reference_name") or "")
            return f'<a href="#{_html.escape(name, quote=True)}">{inner}</a>'
        return inner
    return ""


_ORDERED_NUMERIC_LABEL_RE = re.compile(r"^\d+[.)]?$")
_ORDERED_LIST_TYPES = frozenset({"1", "a", "A", "i", "I"})


def _list_is_ordered(items: list[Mapping]) -> bool:
    if not items or any(item.get("has_checkbox") for item in items):
        return False
    if any(isinstance(item.get("value"), int) or item.get("type") in _ORDERED_LIST_TYPES for item in items):
        return True
    labels = [str(item.get("label") or "").strip() for item in items]
    return bool(labels) and all(bool(_ORDERED_NUMERIC_LABEL_RE.match(lbl)) for lbl in labels)


def _render_rich_caption(caption: Any, depth: int) -> str:
    if not isinstance(caption, Mapping):
        return ""
    body = _rich_inline_html(caption.get("text"), depth + 1)
    credit = _rich_inline_html(caption.get("credit"), depth + 1) if caption.get("credit") is not None else ""
    cite = f"<cite>{credit}</cite>" if credit else ""
    if not body and not cite:
        return ""
    return f"<figcaption>{body}{cite}</figcaption>"


def _render_rich_list_html(items_raw: Any, depth: int) -> str:
    items = [item for item in (items_raw if isinstance(items_raw, list) else []) if isinstance(item, Mapping)]
    if not items:
        return ""
    ordered = _list_is_ordered(items)
    if ordered:
        attrs: list[str] = []
        first_val = items[0].get("value")
        list_type = items[0].get("type")
        is_reversed = (
            len(items) >= 2
            and isinstance(first_val, int)
            and isinstance(items[1].get("value"), int)
            and items[1]["value"] < first_val
        )
        if isinstance(first_val, int) and first_val != 1:
            attrs.append(f'start="{first_val}"')
        if list_type in {"a", "A", "i", "I"}:
            attrs.append(f'type="{list_type}"')
        if is_reversed:
            attrs.append("reversed")
        open_tag = f'<ol {" ".join(attrs)}>' if attrs else "<ol>"
        close_tag = "</ol>"
        expected = first_val if isinstance(first_val, int) else 1
        step = -1 if is_reversed else 1
    else:
        open_tag, close_tag = "<ul>", "</ul>"
        list_type, expected, step = None, None, 1

    rendered_items: list[str] = []
    for item in items:
        li_attrs: list[str] = []
        if ordered:
            val = item.get("value")
            itype = item.get("type")
            if isinstance(val, int) and expected is not None and val != expected:
                li_attrs.append(f'value="{val}"')
                expected = val
            if itype in _ORDERED_LIST_TYPES and itype != (list_type or "1"):
                li_attrs.append(f'type="{itype}"')
            if expected is not None:
                expected += step
        li_open = f'<li {" ".join(li_attrs)}>' if li_attrs else "<li>"
        prefix = ""
        if item.get("has_checkbox"):
            prefix = '<input type="checkbox" checked>' if item.get("is_checked") else '<input type="checkbox">'
        sub_blocks = item.get("blocks")
        if (
            isinstance(sub_blocks, list)
            and len(sub_blocks) == 1
            and isinstance(sub_blocks[0], Mapping)
            and str(sub_blocks[0].get("type") or "").lower() == "paragraph"
        ):
            inner = _rich_inline_html(sub_blocks[0].get("text"), depth + 1)
        elif isinstance(sub_blocks, list) and sub_blocks:
            inner = "\n".join(_rich_blocks_html(sub_blocks, depth + 1))
        else:
            inner = _rich_inline_html(item.get("text"), depth + 1)
        rendered_items.append(f"{li_open}{prefix}{inner}</li>")
    return f"{open_tag}\n" + "\n".join(rendered_items) + f"\n{close_tag}"


def _render_rich_table_html(block: Mapping, depth: int) -> str:
    attrs: list[str] = []
    if block.get("is_bordered"):
        attrs.append("bordered")
    if block.get("is_striped"):
        attrs.append("striped")
    if block.get("is_compact"):
        attrs.append("compact")
    open_tag = f'<table {" ".join(attrs)}>' if attrs else "<table>"
    parts: list[str] = []
    if block.get("caption") is not None:
        cap = _rich_inline_html(block.get("caption"), depth + 1)
        if cap:
            parts.append(f"<caption>{cap}</caption>")
    for row in block.get("cells") if isinstance(block.get("cells"), list) else []:
        if not isinstance(row, list):
            continue
        cells_html: list[str] = []
        for cell in row:
            if not isinstance(cell, Mapping):
                continue
            tag = "th" if cell.get("is_header") else "td"
            cattrs: list[str] = []
            for key in ("colspan", "rowspan"):
                v = cell.get(key)
                if isinstance(v, int) and v > 1:
                    cattrs.append(f'{key}="{v}"')
            for key in ("align", "valign"):
                v = cell.get(key)
                if isinstance(v, str) and v:
                    cattrs.append(f'{key}="{_html.escape(v, quote=True)}"')
            copen = f'<{tag} {" ".join(cattrs)}>' if cattrs else f"<{tag}>"
            cells_html.append(f"{copen}{_rich_inline_html(cell.get('text'), depth + 1)}</{tag}>")
        parts.append("<tr>" + "".join(cells_html) + "</tr>")
    return f"{open_tag}\n" + "\n".join(parts) + "\n</table>"


def _rich_block_html(block: Mapping, depth: int = 0) -> str:
    """Render one Bot API ``RichBlock`` object into Telegram Rich HTML."""
    btype = str(block.get("type") or "").lower()
    if btype == "paragraph":
        return f"<p>{_rich_inline_html(block.get('text'), depth + 1)}</p>"
    if btype == "heading":
        size = block.get("size")
        level = size if isinstance(size, int) and 1 <= size <= 6 else 1
        return f"<h{level}>{_rich_inline_html(block.get('text'), depth + 1)}</h{level}>"
    if btype in {"pre", "code"}:
        body = _rich_inline_html(block.get("text"), depth + 1)
        lang = str(block.get("language") or "").strip()
        if lang:
            return f'<pre><code class="language-{_html.escape(lang, quote=True)}">{body}</code></pre>'
        return f"<pre>{body}</pre>"
    if btype == "footer":
        return f"<footer>{_rich_inline_html(block.get('text'), depth + 1)}</footer>"
    if btype == "divider":
        return "<hr/>"
    if btype == "mathematical_expression":
        return f"<tg-math-block>{block.get('expression') or ''}</tg-math-block>"
    if btype == "anchor":
        return f'<a name="{_html.escape(str(block.get("name") or ""), quote=True)}"></a>'
    if btype == "list":
        return _render_rich_list_html(block.get("items"), depth + 1)
    if btype in {"blockquote", "expandable_blockquote"}:
        tag = "<blockquote expandable>" if btype == "expandable_blockquote" else "<blockquote>"
        sub = block.get("blocks")
        inner = "\n".join(_rich_blocks_html(sub, depth + 1)) if isinstance(sub, list) and sub else _rich_inline_html(block.get("text"), depth + 1)
        credit = _rich_inline_html(block.get("credit"), depth + 1) if block.get("credit") is not None else ""
        cite = f"<cite>{credit}</cite>" if credit else ""
        return f"{tag}{inner}{cite}</blockquote>"
    if btype == "pullquote":
        inner = _rich_inline_html(block.get("text"), depth + 1)
        credit = _rich_inline_html(block.get("credit"), depth + 1) if block.get("credit") is not None else ""
        cite = f"<cite>{credit}</cite>" if credit else ""
        return f"<aside>{inner}{cite}</aside>"
    if btype == "details":
        open_attr = " open" if block.get("is_open") else ""
        summary = _rich_inline_html(block.get("summary"), depth + 1)
        body = "\n".join(_rich_blocks_html(block.get("blocks"), depth + 1))
        return f"<details{open_attr}><summary>{summary}</summary>\n{body}\n</details>" if body else f"<details{open_attr}><summary>{summary}</summary></details>"
    if btype == "table":
        return _render_rich_table_html(block, depth + 1)
    if btype == "buttons":
        align = str(block.get("align") or "").strip()
        align_attr = f' align="{_html.escape(align, quote=True)}"' if align else ""
        btns = "".join(_rich_button_html(b, depth + 1) for b in (block.get("buttons") or []))
        return f"<tg-button-row{align_attr}>{btns}</tg-button-row>"
    if btype in {"collage", "slideshow"}:
        tag = "tg-collage" if btype == "collage" else "tg-slideshow"
        inner = "\n".join(_rich_blocks_html(block.get("blocks"), depth + 1))
        cap = _render_rich_caption(block.get("caption"), depth + 1)
        return f"<{tag}>{inner}{cap}</{tag}>"
    if btype == "map":
        loc = block.get("location") if isinstance(block.get("location"), Mapping) else {}
        lat, lon = loc.get("latitude", ""), loc.get("longitude", "")
        zoom = block.get("zoom")
        zoom_attr = f' zoom="{zoom}"' if isinstance(zoom, int) else ""
        tag = f'<tg-map lat="{lat}" long="{lon}"{zoom_attr}/>'
        cap = _render_rich_caption(block.get("caption"), depth + 1)
        return f"<figure>{tag}{cap}</figure>" if cap else tag
    if btype in {"photo", "video", "animation", "audio", "voice_note", "document"}:
        spoiler = " tg-spoiler" if block.get("has_spoiler") else ""
        if btype == "photo":
            media_tag = f"<img{spoiler}/>"
        elif btype in {"video", "animation"}:
            media_tag = f"<video{spoiler}></video>"
        elif btype in {"audio", "voice_note"}:
            media_tag = "<audio></audio>"
        else:
            media_tag = "<tg-document></tg-document>"
        cap = _render_rich_caption(block.get("caption"), depth + 1)
        return f"<figure>{media_tag}{cap}</figure>" if cap else media_tag
    if btype == "thinking":
        return f"<tg-thinking>{_rich_inline_html(block.get('text'), depth + 1)}</tg-thinking>"
    # Unknown future block type: preserve any text/blocks without silently dropping content.
    parts: list[str] = []
    for key in ("text", "summary", "expression"):
        if key in block:
            parts.append(_rich_inline_html(block[key], depth + 1))
    if isinstance(block.get("blocks"), list):
        parts.extend(_rich_blocks_html(block["blocks"], depth + 1))
    return "\n".join(p for p in parts if p)


def _rich_blocks_html(blocks: Any, depth: int = 0) -> list[str]:
    if depth > _MAX_RICH_DEPTH or not isinstance(blocks, list):
        return []
    out: list[str] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        rendered = _rich_block_html(block, depth)
        if rendered:
            out.append(rendered)
    return out


def rich_message_html(message: Any) -> str:
    """HTML-preserving rendering of a Bot API ``rich_message`` payload ("" when absent)."""
    rich = _get_rich_message_dict(message)
    if rich is None:
        return ""
    return "\n".join(_rich_blocks_html(rich.get("blocks"))).strip()


def render_inbound_html(message: Any) -> str:
    """Message content with Telegram formatting, Rich Message blocks & custom emojis as raw HTML tags.

    Bot API 10.1 Rich Messages arrive with BOTH ``rich_message`` (structured blocks) AND a plain
    fallback in ``text`` (with empty ``entities``), so ``rich_message`` takes precedence whenever
    present. Ordinary unformatted messages return plain text verbatim.
    """
    rich_html = rich_message_html(message)
    if rich_html:
        return rich_html
    text = getattr(message, "text", None)
    if text:
        entities = getattr(message, "entities", None) or []
    else:
        text = getattr(message, "caption", None) or ""
        entities = getattr(message, "caption_entities", None) or []
    if not text:
        return ""
    return _render_entities_as_html(text, entities)


def render_quote_html(quote: Any, replied: Any) -> str:
    """Partial quote with its formatting/custom-emoji entities AND shifted ``text_link`` entities rendered as HTML."""
    text = getattr(quote, "text", None)
    if not text or not isinstance(text, str):
        return text
    quote_entities = list(getattr(quote, "entities", None) or ())
    # Also inherit hidden text_link entities from the replied message when quote position matches.
    source = getattr(replied, "text", None)
    if source:
        src_entities = getattr(replied, "entities", None) or []
    else:
        source = getattr(replied, "caption", None) or ""
        src_entities = getattr(replied, "caption_entities", None) or []
    if isinstance(source, str) and src_entities:
        try:
            position = int(getattr(quote, "position", -1))
        except (TypeError, ValueError):
            position = -1
        start = _code_point_index(source, position) if 0 <= position <= _utf16_length(source) else None
        if start is not None and source[start : start + len(text)] == text:
            quote_end = position + _utf16_length(text)
            for entity in src_entities:
                etype = str(getattr(entity, "type", "")).split(".")[-1].lower()
                if etype != "text_link":
                    continue
                try:
                    offset, length = int(getattr(entity, "offset", -1)), int(getattr(entity, "length", 0))
                except (TypeError, ValueError):
                    continue
                if position <= offset and offset + length <= quote_end:
                    quote_entities.append(SimpleNamespace(
                        type="text_link", offset=offset - position, length=length,
                        url=getattr(entity, "url", None),
                    ))
    rendered = _render_entities_as_html(text, quote_entities)
    replied_src = getattr(replied, "text", None) or getattr(replied, "caption", None) or ""
    if (rendered and isinstance(replied_src, str) and replied_src.startswith(_CRON_DELIVERY_PREFIX)
            and not rendered.startswith(_CRON_DELIVERY_PREFIX)):
        return f"{replied_src.splitlines()[0]}\n…\n{rendered}"
    return rendered


def _collect_rich_custom_emojis(node: Any, found: dict[str, str], limit: int, depth: int = 0) -> None:
    if depth > _MAX_RICH_DEPTH or len(found) >= limit:
        return
    if isinstance(node, list):
        for item in node:
            _collect_rich_custom_emojis(item, found, limit, depth + 1)
    elif isinstance(node, Mapping):
        if str(node.get("type") or "").lower() == "custom_emoji":
            cid = str(node.get("custom_emoji_id") or "").strip()
            if cid.isdigit() and cid not in found:
                found[cid] = str(node.get("alternative_text") or node.get("text") or "")
                if len(found) >= limit:
                    return
        for val in node.values():
            if isinstance(val, (list, Mapping)):
                _collect_rich_custom_emojis(val, found, limit, depth + 1)


def _extract_custom_emojis_from_single(message: Any, found: dict[str, str], limit: int) -> None:
    if message is None or len(found) >= limit:
        return
    for text_attr, ent_attr in (("text", "entities"), ("caption", "caption_entities")):
        text = getattr(message, text_attr, None) or ""
        entities = getattr(message, ent_attr, None) or []
        if not text or not entities:
            continue
        utf16_len = _utf16_length(text)
        for entity in entities:
            etype = str(getattr(entity, "type", "")).split(".")[-1].lower()
            if etype != "custom_emoji":
                continue
            cid = str(getattr(entity, "custom_emoji_id", "") or "").strip()
            if not cid.isdigit() or cid in found:
                continue
            alt = ""
            try:
                off = int(getattr(entity, "offset", -1))
                length = int(getattr(entity, "length", 0))
                if 0 <= off and length > 0 and off + length <= utf16_len:
                    s, e = _code_point_index(text, off), _code_point_index(text, off + length)
                    if s is not None and e is not None:
                        alt = text[s:e]
            except (TypeError, ValueError):
                pass
            found[cid] = alt
            if len(found) >= limit:
                return
    rich = _get_rich_message_dict(message)
    if rich is not None:
        _collect_rich_custom_emojis(rich, found, limit)


def extract_custom_emoji_ids(message: Any, *, include_reply: bool = True, limit: int = 4) -> list[tuple[str, str]]:
    """Return up to *limit* unique ``(custom_emoji_id, alt_text)`` pairs from *message* (and its quote/reply)."""
    found: dict[str, str] = {}
    _extract_custom_emojis_from_single(message, found, limit)
    quote = getattr(message, "quote", None)
    if quote is not None and len(found) < limit:
        _extract_custom_emojis_from_single(SimpleNamespace(text=getattr(quote, "text", None), entities=getattr(quote, "entities", None)), found, limit)
    if include_reply and len(found) < limit:
        _extract_custom_emojis_from_single(getattr(message, "reply_to_message", None), found, limit)
    return list(found.items())
