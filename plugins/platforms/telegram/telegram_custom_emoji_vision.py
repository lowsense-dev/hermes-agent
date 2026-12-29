"""Download and cache Telegram custom emoji previews so vision-capable models can see them.

When a user sends custom/premium emojis in a Telegram message (or reply/quote), this module resolves
their stickers via Bot API ``getCustomEmojiStickers``, renders each static WEBP or animated/video
thumbnail onto a neutral mid-gray 128x128 PNG canvas (so monochrome white/black icons such as
``TgAndroidIcons`` remain clearly visible), caches them on disk under
``~/.hermes/image_cache/custom_emojis/``, and stores lightweight metadata in
``event.metadata["telegram_custom_emojis"]`` without polluting ``event.media_urls`` (preserving
text-only steer/redirect routing).
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("plugins.platforms.telegram.adapter")

_MAX_EMOJIS_PER_MESSAGE = 4
_FETCH_TIMEOUT_S = 5.0
_PREVIEW_SIZE = 128
_PREVIEW_BG_RGBA = (128, 128, 128, 255)
_MAX_STICKER_BYTES = 2 * 1024 * 1024
_META_CACHE: dict[str, dict[str, str]] = {}
_META_LOADED = False


def _cache_dir() -> Path:
    from hermes_constants import get_hermes_home

    d = get_hermes_home() / "image_cache" / "custom_emojis"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _meta_path() -> Path:
    return _cache_dir() / "meta.json"


def _load_meta_sync() -> dict[str, dict[str, str]]:
    global _META_LOADED
    if _META_LOADED:
        return _META_CACHE
    _META_LOADED = True
    path = _meta_path()
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(k, str) and isinstance(v, dict):
                        _META_CACHE[k] = {
                            "alt": str(v.get("alt") or "")[:16],
                            "set_name": str(v.get("set_name") or "")[:128],
                        }
    except Exception:
        logger.debug("[Telegram] custom emoji meta cache read failed", exc_info=True)
    return _META_CACHE


def _save_meta_sync() -> None:
    path = _meta_path()
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_META_CACHE, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        logger.debug("[Telegram] custom emoji meta cache write failed", exc_info=True)


def _render_preview_png_sync(raw_bytes: bytes, out_path: Path) -> bool:
    """Composite decoded sticker/thumbnail bytes onto a neutral mid-gray PNG canvas."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as src:
            rgba = src.convert("RGBA")
            rgba.thumbnail((_PREVIEW_SIZE - 16, _PREVIEW_SIZE - 16), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (_PREVIEW_SIZE, _PREVIEW_SIZE), _PREVIEW_BG_RGBA)
            offset = ((_PREVIEW_SIZE - rgba.width) // 2, (_PREVIEW_SIZE - rgba.height) // 2)
            canvas.alpha_composite(rgba, offset)
            rgb = canvas.convert("RGB")
            tmp = out_path.with_suffix(".tmp.png")
            rgb.save(tmp, format="PNG", optimize=True)
            tmp.replace(out_path)
        return True
    except Exception:
        logger.debug("[Telegram] failed rendering custom emoji preview %s", out_path.name, exc_info=True)
        return False


async def _download_sticker_bytes(adapter: Any, sticker: Any) -> Optional[bytes]:
    """Download static sticker image or animated/video thumbnail bytes (bounded size)."""
    from plugins.platforms.telegram.telegram_media_fetch import fetch_telegram_file, local_root

    is_animated = bool(getattr(sticker, "is_animated", False))
    is_video = bool(getattr(sticker, "is_video", False))
    source = getattr(sticker, "thumbnail", None) if (is_animated or is_video) else sticker
    if source is None:
        source = getattr(sticker, "thumb", None)
    if source is None:
        return None
    fsize = getattr(source, "file_size", None)
    if isinstance(fsize, int) and fsize > _MAX_STICKER_BYTES:
        return None
    _, data = await fetch_telegram_file(source, "custom_emoji", local_root(adapter))
    return bytes(data) if data else None


async def cache_inbound_custom_emojis(
    adapter: Any, message: Any, event: Any, *, limit: int = _MAX_EMOJIS_PER_MESSAGE,
) -> list[dict[str, str]]:
    """Resolve and cache preview PNGs for custom emojis in *message* (and its quote/reply).

    Attaches results to ``event.metadata["telegram_custom_emojis"]`` and never raises.
    """
    from plugins.platforms.telegram.telegram_entities import extract_custom_emoji_ids

    pairs = extract_custom_emoji_ids(message, include_reply=True, limit=limit)
    if not pairs:
        return []

    bot = getattr(adapter, "_bot", None)
    cache_root = _cache_dir()
    meta = await asyncio.to_thread(_load_meta_sync)
    missing_ids: list[str] = []
    for cid, _alt in pairs:
        png = cache_root / f"ce_{cid}.png"
        if not png.is_file() or cid not in meta:
            missing_ids.append(cid)

    if missing_ids and bot is not None and callable(getattr(bot, "get_custom_emoji_stickers", None)):
        try:
            stickers = await asyncio.wait_for(
                bot.get_custom_emoji_stickers(custom_emoji_ids=missing_ids),
                timeout=_FETCH_TIMEOUT_S,
            )
        except Exception as exc:
            logger.debug("[Telegram] get_custom_emoji_stickers failed: %s", exc)
            stickers = ()

        meta_dirty = False
        for sticker in stickers or ():
            cid = str(getattr(sticker, "custom_emoji_id", "") or "").strip()
            if not cid.isdigit():
                continue
            alt = str(getattr(sticker, "emoji", "") or "")[:16]
            set_name = str(getattr(sticker, "set_name", "") or "")[:128]
            meta[cid] = {"alt": alt, "set_name": set_name}
            meta_dirty = True
            png = cache_root / f"ce_{cid}.png"
            if not png.is_file():
                try:
                    raw = await asyncio.wait_for(_download_sticker_bytes(adapter, sticker), timeout=_FETCH_TIMEOUT_S)
                    if raw:
                        await asyncio.to_thread(_render_preview_png_sync, raw, png)
                except Exception as exc:
                    logger.debug("[Telegram] custom emoji %s preview download failed: %s", cid, exc)
        if meta_dirty:
            await asyncio.to_thread(_save_meta_sync)

    records: list[dict[str, str]] = []
    for cid, msg_alt in pairs:
        info = meta.get(cid) or {}
        alt = info.get("alt") or msg_alt or ""
        set_name = info.get("set_name") or ""
        png = cache_root / f"ce_{cid}.png"
        rec: dict[str, str] = {"id": cid, "alt": alt[:16]}
        if set_name:
            rec["set_name"] = set_name[:128]
        if png.is_file():
            rec["path"] = str(png)
        records.append(rec)

    if records:
        if not isinstance(getattr(event, "metadata", None), dict):
            event.metadata = {}
        event.metadata["telegram_custom_emojis"] = records
    return records
