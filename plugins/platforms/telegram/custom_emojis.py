"""Telegram Android Icons (``TgAndroidIcons``) custom emoji styling for Telegram output.

Maps standard Unicode UI/prose emojis to visually verified custom emoji IDs from the
``https://t.me/addemoji/TgAndroidIcons`` pack, preserving each icon's exact registered fallback
``alt`` emoji so Telegram renders the custom icon when supported and degrades cleanly otherwise.

Code fences, inline code spans, math regions, existing custom-emoji tags/links, Markdown links,
and HTML tags/attributes are never modified. Both Markdown and HTML transforms are idempotent.
"""

from __future__ import annotations

import re
from typing import Mapping

from plugins.platforms.telegram.rich_code_regions import map_outside_code

PACK_SHORT_NAME = "TgAndroidIcons"

# Normalized emoji key (without U+FE0F) -> (custom_emoji_id, exact_pack_alt_emoji).
# Every (id, alt) pair below was verified directly against the TgAndroidIcons sticker set.
TG_ANDROID_ICONS: dict[str, tuple[str, str]] = {
    # Status, alerts, outcomes
    "\u26a0": ("5881702736843511327", "\u26a0\ufe0f"),      # ⚠️ warning triangle
    "\U0001f7e1": ("5881702736843511327", "\u26a0\ufe0f"),  # 🟡 cancelled / caution -> warning triangle
    "\u2705": ("5776375003280838798", "\u2705"),            # ✅ circle checkmark
    "\u2714": ("5825794181183836432", "\u2714\ufe0f"),      # ✔️ single checkmark
    "\u2713": ("5825794181183836432", "\u2714\ufe0f"),      # ✓  checkmark alias
    "\u2611": ("5825794181183836432", "\u2714\ufe0f"),      # ☑  checked box alias
    "\u2610": ("5994324703559290598", "\u26aa\ufe0f"),      # ☐  unchecked box -> hollow circle
    "\u274c": ("5778527486270770928", "\u274c"),            # ❌ circle X
    "\u2717": ("5778527486270770928", "\u274c"),            # ✗  cross alias
    "\u2716": ("5778527486270770928", "\u274c"),            # ✖  heavy cross alias
    "\u274e": ("5778527486270770928", "\u274c"),            # ❎ cross mark alias
    "\u2753": ("5873121512445187130", "\u2753"),            # ❓ circle question
    "\u2757": ("5879813604068298387", "\u2757\ufe0f"),      # ❗️ circle exclamation
    "\u2139": ("5879785854284599288", "\u2139\ufe0f"),      # ℹ️ circle info
    "\U0001f6ab": ("5872829476143894491", "\U0001f6ab"),    # 🚫 prohibition circle
    "\u26d4": ("5872829476143894491", "\U0001f6ab"),        # ⛔ no-entry alias
    "\U0001f6d1": ("5872829476143894491", "\U0001f6ab"),    # 🛑 stop sign alias
    "\U0001f534": ("5967333011652350314", "\U0001f534"),    # 🔴 status/record dot

    # Lifecycle, redirect, steer, refresh, time, waiting
    "\u21aa": ("5875506366050734240", "\u27a1\ufe0f"),      # ↪  redirected current run -> curved forward arrow
    "\u21b7": ("5875506366050734240", "\u27a1\ufe0f"),      # ↷  kept edits / forward curve
    "\u23e9": ("5886455371559604605", "\u27a1\ufe0f"),      # ⏩ steered into current run -> arrow in bubble
    "\u23ed": ("5877468380125990242", "\u27a1\ufe0f"),      # ⏭  skipped -> outlined forward arrow
    "\u21a9": ("5875082500023258804", "\u2b05\ufe0f"),      # ↩️ undo / cancelled -> curved return arrow
    "\u21b6": ("5875082500023258804", "\u2b05\ufe0f"),      # ↶  undone turns -> curved return arrow
    "\u25c0": ("5877629862306385808", "\u25c0\ufe0f"),      # ◀️ back arrow
    "\u25b6": ("5775981206319402773", "\U0001f39e"),        # ▶️ play
    "\U0001f504": ("5877410604225924969", "\U0001f504"),    # 🔄 refresh circle
    "\u21bb": ("5845943483382110702", "\U0001f504"),        # ↻  resumed session -> clockwise refresh
    "\u21ba": ("5843799474362652262", "\U0001f504"),        # ↺  transcript / history -> counter-clockwise clock
    "\u267b": ("5877410604225924969", "\U0001f504"),        # ♻️ recovery/recycle alias
    "\U0001f501": ("6005843436479975944", "\U0001f501"),    # 🔁 repeat/loop
    "\U0001f500": ("6005843436479975944", "\U0001f501"),    # 🔀 delegation/branch alias
    "\U0001f503": ("6006085522311614682", "\U0001f503"),    # 🔃 sync arrows
    "\u23f3": ("5778550614669660455", "\u23f2"),            # ⏳ hourglass -> dotted timer
    "\u231b": ("5778550614669660455", "\u23f2"),            # ⌛ hourglass done -> dotted timer
    "\u23f1": ("5778550614669660455", "\u23f2"),            # ⏱️ stopwatch -> dotted timer
    "\u23f2": ("5778550614669660455", "\u23f2"),            # ⏲️ timer
    "\u23f0": ("5985616167740379273", "\u23f0"),            # ⏰ alarm / cron
    "\U0001f552": ("5778605968208170641", "\U0001f552"),    # 🕒 clock
    "\U0001f553": ("5776213190387961618", "\U0001f553"),    # 🕓 pending clock
    "\u23f8": ("5776213190387961618", "\U0001f553"),        # ⏸️ paused -> pending clock
    "\u2795": ("5775937998948404844", "\u2795"),            # ➕ add / plus circle
    "\u267e": ("5908972566537572230", "\u267e"),            # ♾️ infinity / approve always
    "\u2624": ("5931621672846103580", "\U0001f4ab"),        # ☤  Hermes update/brand card -> sparkles

    # Tools, actions, system, files
    "\u26a1": ("5843553939672274145", "\u26a1\ufe0f"),      # ⚡️ lightning / fast
    "\u2699": ("5877260593903177342", "\u2699"),            # ⚙️ gear / settings
    "\U0001f6e0": ("5988023995125993550", "\U0001f6e0"),    # 🛠️ wrench
    "\U0001f527": ("5988023995125993550", "\U0001f6e0"),    # 🔧 wrench alias
    "\U0001f528": ("5875450995332353523", "\U0001f528"),    # 🔨 hammer
    "\U0001f4bb": ("5967816500415827773", "\U0001f4bb"),    # 💻 laptop / terminal
    "\U0001f5a5": ("5967816500415827773", "\U0001f4bb"),    # 🖥️ desktop alias
    "\U0001f310": ("5879585266426973039", "\U0001f310"),    # 🌐 globe / web
    "\U0001f50e": ("5874960879434338403", "\U0001f50e"),    # 🔎 search
    "\U0001f50d": ("5874960879434338403", "\U0001f50e"),    # 🔍 search alias
    "\U0001f517": ("5877465816030515018", "\U0001f517"),    # 🔗 link / connector
    "\U0001f50c": ("5877465816030515018", "\U0001f517"),    # 🔌 plugin/MCP alias
    "\U0001f4c1": ("5877482652302315100", "\U0001f4c1"),    # 📁 folder
    "\U0001f4c2": ("6017174676898321263", "\U0001f4c2"),    # 📂 open folder
    "\U0001f4c4": ("5839323457015256759", "\U0001f4c4"),    # 📄 file / page
    "\U0001f4d6": ("5897850551156084824", "\U0001f4d6"),    # 📖 read / book
    "\U0001f4da": ("5897850551156084824", "\U0001f4d6"),    # 📚 skills/books alias
    "\U0001f5d2": ("5877597667231534929", "\U0001f5d2"),    # 🗒 notepad
    "\U0001f4dd": ("5877597667231534929", "\U0001f5d2"),    # 📝 note / skill manage
    "\U0001f4cb": ("5875462364110787088", "\U0001f5c2"),    # 📋 todo / checklist
    "\U0001f5c2": ("5875462364110787088", "\U0001f5c2"),    # 🗂 list / index
    "\U0001f5c3": ("5967456680940671207", "\U0001f5c3"),    # 🗃 archive box
    "\U0001f4be": ("5967456680940671207", "\U0001f5c3"),    # 💾 save / memory -> archive box
    "\U0001f5dc": ("5967456680940671207", "\U0001f5c3"),    # 🗜️ compress -> archive box
    "\u270f": ("5879841310902324730", "\u270f\ufe0f"),      # ✏️ pencil / edit
    "\u270d": ("5879841310902324730", "\u270f\ufe0f"),      # ✍️ write alias
    "\U0001f58a": ("5985774024968379294", "\U0001f58a"),    # 🖊 edit box
    "\U0001f5d1": ("5879896690210639947", "\U0001f5d1"),    # 🗑️ trash / delete
    "\U0001f4ce": ("5877495434124988415", "\U0001f4ce"),    # 📎 attachment
    "\U0001f4cc": ("5908961403917570106", "\U0001f4cc"),    # 📌 pin
    "\U0001f516": ("5843862283964390528", "\U0001f516"),    # 🔖 bookmark
    "\U0001f4e6": ("5924720918826848520", "\U0001f4e6"),    # 📦 package
    "\U0001f4e4": ("5877540355187937244", "\U0001f4e4"),    # 📤 upload / outbox
    "\U0001f4e5": ("5877307202888273539", "\U0001f4e5"),    # 📥 download / inbox

    # Security & auth
    "\U0001f512": ("5832546462478635761", "\U0001f512"),    # 🔒 locked
    "\U0001f510": ("5832546462478635761", "\U0001f512"),    # 🔐 locked-with-key alias
    "\U0001f513": ("6034962180875490251", "\U0001f513"),    # 🔓 unlocked
    "\U0001f511": ("6005570495603282482", "\U0001f511"),    # 🔑 key
    "\U0001f6e1": ("5926783847453692661", "\U0001f6e1"),    # 🛡️ shield

    # Agent, chat, analytics, media
    "\U0001f916": ("5931415565955503486", "\U0001f916"),    # 🤖 robot / agent
    "\U0001f9e0": ("5931415565955503486", "\U0001f916"),    # 🧠 memory/brain -> robot
    "\U0001f4ac": ("5886666250158870040", "\U0001f4ac"),    # 💬 chat / reply
    "\U0001f4ad": ("5886666250158870040", "\U0001f4ac"),    # 💭 thought / reasoning
    "\U0001f464": ("5771887475421090729", "\U0001f464"),    # 👤 user
    "\U0001f4ca": ("5913702317667913862", "\U0001f4ca"),    # 📊 chart / usage
    "\U0001f4c8": ("5776219138917668486", "\U0001f4c8"),    # 📈 trend
    "\U0001f441": ("5960714428394507968", "\U0001f441"),    # 👁️ vision / eye
    "\U0001f440": ("5960714428394507968", "\U0001f441"),    # 👀 eyes alias
    "\U0001f50a": ("5890997763331591703", "\U0001f50a"),    # 🔊 speaker / TTS
    "\U0001f507": ("5890838600433536921", "\U0001f507"),    # 🔇 muted
    "\U0001f399": ("5897853622057700958", "\U0001f399"),    # 🎙️ studio mic / STT
    "\U0001f3a4": ("5897853622057700958", "\U0001f399"),    # 🎤 mic alias
    "\U0001f3a8": ("5814690801665446789", "\U0001f3a8"),    # 🎨 image gen / theme
    "\U0001f9ea": ("5897607722295103204", "\U0001f9ea"),    # 🧪 browser CDP / lab
    "\U0001f39b": ("5875431869842985304", "\U0001f39b"),    # 🎛️ controls
    "\U0001f4e2": ("5771695636411847302", "\U0001f4e2"),    # 📢 announcement
    "\u2709": ("5967280668885913944", "\u2709\ufe0f"),      # ✉️ message / mail
    "\U0001f4ec": ("5967280668885913944", "\u2709\ufe0f"),  # 📬 mail alias
    "\U0001f4ab": ("5931621672846103580", "\U0001f4ab"),    # 💫 sparkles
    "\u2728": ("5931621672846103580", "\U0001f4ab"),        # ✨ sparkles alias
    "\u2726": ("5931621672846103580", "\U0001f4ab"),        # ✦  sparkle alias
    "\u2b50": ("5874948844935974490", "\u2b50\ufe0f"),      # ⭐️ star
    "\U0001f195": ("5886306834410640699", "\U0001f195"),    # 🆕 new
    "\U0001f525": ("6008118472066732010", "\U0001f525"),    # 🔥 fire
    "\U0001f44d": ("5992199545151295755", "\U0001f44d"),    # 👍 thumbs up
    "\U0001f44e": ("5994368422031397063", "\U0001f44e"),    # 👎 thumbs down
    "\u2708": ("5875465628285931233", "\u2708\ufe0f"),      # ✈️ telegram / plane
    "\U0001f4a1": ("5985617073978481575", "\U0001f4ac"),    # 💡 tip / lightbulb bubble
    "\U0001f914": ("5924719252379537729", "\U0001f914"),    # 🤔 thinking
    "\U0001f3ad": ("5891093751555694829", "\U0001f3ad"),    # 🎭 personality / mask
    "\U0001f4b3": ("5927169041595634481", "\U0001f4b3"),    # 💳 balance / card
    "\U0001f5bc": ("5888799736508454231", "\U0001f5bc"),    # 🖼️ image / preview
    "\U0001f3b2": ("5960608239623082921", "\U0001f3b2"),    # 🎲 dice
    "\U0001f3ac": ("5775981206319402773", "\U0001f39e"),    # 🎬 video / clip
}


def custom_emoji_html(symbol: str, *, enabled: bool = True) -> str:
    """Return a ``<tg-emoji>`` tag for *symbol* when *enabled* and mapped, else *symbol* verbatim."""
    if not symbol:
        return ""
    if enabled:
        pair = TG_ANDROID_ICONS.get(symbol.replace("\ufe0f", ""))
        if pair is not None:
            emoji_id, alt = pair
            return f'<tg-emoji emoji-id="{emoji_id}">{alt}</tg-emoji>'
    return symbol


def _build_emoji_regex(mapping: Mapping[str, tuple[str, str]]) -> re.Pattern[str]:
    # Longest-first alternation; allow an optional trailing U+FE0F variation selector.
    tokens = sorted(mapping.keys(), key=len, reverse=True)
    return re.compile("(?:" + "|".join(re.escape(tok) for tok in tokens) + ")\ufe0f?")


_EMOJI_RE = _build_emoji_regex(TG_ANDROID_ICONS)

# Markdown regions inside non-code prose where we must NOT substitute emojis:
# - Bot API 10.1 HTML button blocks (Markdown is NOT parsed inside <tg-button-row>/<tg-button>)
# - existing custom emoji links ![alt](tg://emoji?id=...)
# - markdown links/images !?[label](target) (avoid nesting links inside labels/URLs)
# - display/inline math $$...$$, \[...\], \(...\)
# - raw HTML tags <tg-emoji ...>...</tg-emoji> and <...>
_MD_PROTECTED_RE = re.compile(
    r"<tg-button-row\b[^>]*>[\s\S]*?</tg-button-row>"
    r"|<tg-button\b[^>]*>[\s\S]*?</tg-button>"
    r"|<tg-emoji\b[^>]*>.*?</tg-emoji>"
    r"|!\[[^\[\]]*\]\(tg://emoji\?id=\d+\)"
    r"|!?\[[^\[\]]*\]\([^()\n]*(?:\([^()\n]*\)[^()\n]*)*\)"
    r"|\$\$[\s\S]*?\$\$"
    r"|\\\[[\s\S]*?\\\]"
    r"|\\\([\s\S]*?\\\)"
    r"|<[^>\n]+>",
    re.IGNORECASE,
)

# HTML token split: tags vs text runs.
_HTML_TAG_RE = re.compile(r"(</?[a-zA-Z][a-zA-Z0-9-]*(?:\s[^>]*)?>)")
_HTML_PROTECTED_TAGS = frozenset({"code", "pre", "tg-emoji"})


def _replace_emojis_md_segment(segment: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        base = match.group(0).replace("\ufe0f", "")
        pair = TG_ANDROID_ICONS.get(base)
        if pair is None:
            return match.group(0)
        emoji_id, alt = pair
        return f"![{alt}](tg://emoji?id={emoji_id})"

    return _EMOJI_RE.sub(_sub, segment)


def _replace_emojis_md_prose(prose: str) -> str:
    out: list[str] = []
    pos = 0
    for match in _MD_PROTECTED_RE.finditer(prose):
        if match.start() > pos:
            out.append(_replace_emojis_md_segment(prose[pos:match.start()]))
        out.append(match.group(0))
        pos = match.end()
    if pos < len(prose):
        out.append(_replace_emojis_md_segment(prose[pos:]))
    return "".join(out)


def apply_custom_emojis_markdown(text: str) -> str:
    """Replace mapped Unicode emojis outside code/links/math/HTML with Telegram custom emoji Markdown.

    Idempotent: existing ``![alt](tg://emoji?id=...)`` and ``<tg-emoji>`` spans stay untouched.
    """
    if not text or not _EMOJI_RE.search(text):
        return text
    return map_outside_code(text, _replace_emojis_md_prose)


def apply_custom_emojis_html(text: str) -> str:
    """Replace mapped Unicode emojis outside ``<code>``/``<pre>``/``<tg-emoji>`` and HTML tags."""
    if not text or not _EMOJI_RE.search(text):
        return text

    def _sub(match: re.Match[str]) -> str:
        base = match.group(0).replace("\ufe0f", "")
        pair = TG_ANDROID_ICONS.get(base)
        if pair is None:
            return match.group(0)
        emoji_id, alt = pair
        return f'<tg-emoji emoji-id="{emoji_id}">{alt}</tg-emoji>'

    parts = _HTML_TAG_RE.split(text)
    depths = {tag: 0 for tag in _HTML_PROTECTED_TAGS}
    out: list[str] = []
    for index, part in enumerate(parts):
        if index % 2 == 1:
            # Tag token
            lower = part.lstrip("<").split(None, 1)[0].rstrip("/>").lower()
            closing = lower.startswith("/")
            name = lower[1:] if closing else lower
            if name in depths:
                if closing:
                    depths[name] = max(0, depths[name] - 1)
                elif not part.rstrip().endswith("/>"):
                    depths[name] += 1
            out.append(part)
        else:
            if any(depths.values()):
                out.append(part)
            else:
                out.append(_EMOJI_RE.sub(_sub, part))
    return "".join(out)


def strip_custom_emojis_markdown(text: str) -> str:
    """Collapse ``![alt](tg://emoji?id=...)`` back to ``alt`` (for plain-text fallbacks)."""
    if not text or "tg://emoji?id=" not in text:
        return text
    return re.sub(r"!\[([^\[\]]+)\]\(tg://emoji\?id=\d+\)", r"\1", text)
