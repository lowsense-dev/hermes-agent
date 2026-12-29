"""Resolved-prompt edits that keep the request visible, kept out of the adapter facade.

Replacing an approval or slash-confirm prompt with only the decision ("✅ Approved once by Ana")
erases what was approved, so a shared chat loses its record. The edit keeps the prompt's own
rendering (``Message.text_html`` rebuilds it from the entities, code block included), drops the
"if you don't answer within N minutes" line that no longer applies, and appends the decision.
"""

from __future__ import annotations

import html
import logging
from typing import Any

logger = logging.getLogger(__name__)


async def edit_keeping_prompt(adapter: Any, query: Any, decision: str) -> None:
    """Append *decision* to the prompt and drop its buttons; uses Rich Messages when cached/active
    or HTML ``text_html`` fallback, collapsing to decision-only if the edit exceeds length limits."""
    from telegram.error import BadRequest, NetworkError
    from plugins.platforms.telegram.rich_control import (
        edit_query_rich_or_legacy, escape_rich_inline, resolve_prompt_body,
    )

    msg = getattr(query, "message", None)
    rich_body, deadline = resolve_prompt_body(adapter, query)
    body_html = getattr(msg, "text_html", None) if msg else None
    has_cached_rich = bool(
        msg is not None
        and (adapter.__dict__.get("_rich_prompt_bodies") or {}).get((str(getattr(msg, "chat_id", "")), str(getattr(msg, "message_id", ""))))
    )

    if has_cached_rich and adapter._rich_transport_available():
        clean_body = rich_body.replace(deadline, "") if deadline else rich_body
        clean_body = clean_body.replace(adapter._ea_deadline_line(), "")
        resolved_md = f"{clean_body}\n\n— **{escape_rich_inline(decision)}**"
        if await edit_query_rich_or_legacy(
            adapter, query, resolved_md, reply_markup=None,
            legacy_text=f"{html.escape(clean_body)}\n\n— {html.escape(decision)}", legacy_parse_mode="HTML",
        ):
            return

    if isinstance(body_html, str) and body_html:
        body_html = body_html.replace(adapter._ea_deadline_line(), "")  # same escaping as text_html
        try:
            await query.edit_message_text(text=f"{body_html}\n\n— {html.escape(decision)}", parse_mode="HTML", reply_markup=None)
            return
        except BadRequest:  # too long / unparsable: the decision-only edit below still clears the buttons
            pass
        except NetworkError as exc:  # network/timeout: the edit may have landed, so keep the prompt as is
            logger.debug("Telegram resolved-prompt edit failed: %s", exc)
            return
    await adapter._edit_md_quiet(query, decision, rich_md=f"**{escape_rich_inline(decision)}**")
