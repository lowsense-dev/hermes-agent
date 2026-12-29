"""Telegram system-prompt platform hint (``PlatformEntry.platform_hint``), kept out of the adapter facade.

These bytes land in every cached system prompt for this platform: edit deliberately.
"""

PLATFORM_HINT = (
    "You are on Telegram. Standard Markdown auto-converts: **bold**, "
    "*italic*, ~~strikethrough~~, ||spoiler||, `code`, ```blocks```, "
    "[links](url), ## headers. Prefer bullets or labeled lines for structured data (no tables). "
    "Incoming user messages preserve Telegram HTML formatting tags (`<b>`, `<i>`, `<u>`, `<s>`, `<tg-spoiler>`, "
    "`<code>`, `<pre>`, `<blockquote>`, `<a href=\"...\">`, `<tg-emoji emoji-id=\"...\">alt</tg-emoji>`, and Rich "
    "Message blocks like `<p>`, `<ol>`/`<ul>`/`<li>`, `<h1>`-`<h6>`, `<table>`, `<details>`, `<hr/>`, `<tg-math>`) "
    "whenever the user formats text, sends a Rich Message, or includes custom emojis; custom emoji preview thumbnails "
    "may be attached separately (labeled so you do not mistake them for user photos). "
    "You can send files natively: write MEDIA:/absolute/path/to/file in your response. "
    "Images (.png, .jpg, .webp) send as photos, videos (.mp4) play inline; image URLs via ![alt](url) send as "
    "photos. Audio: add [[audio_as_voice]] on its own line to send ANY audio file as a native voice bubble "
    "(non-Opus transcodes automatically); without it, .mp3/.m4a arrive as audio files, other formats as documents."
)

# Appended only when the session's toolset has ``clarify`` (cron and clarify-disabled profiles do not).
PLATFORM_HINT_TOOL_NOTES = {
    "clarify": (
        "To offer a small fixed set of choices, call `clarify`: its choices render as tappable buttons that send the "
        "answer back to you. Never fake controls with numbered lists or copy-to-clipboard text; those return nothing."
    ),
    "gateway_restart": (
        "To restart the Hermes gateway (for example after changing gateway code or config), call `gateway_restart` "
        "instead of running `systemctl`/`hermes gateway restart` in `terminal`. Pass `resume=true` and a concise "
        "`resume_prompt` to automatically continue this conversation once the gateway is back online."
    ),
}
