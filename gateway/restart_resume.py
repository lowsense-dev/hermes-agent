"""Planned self-restart resume markers, anti-loop guard, and interrupted-turn auto-resume.

Supports two complementary restart-recovery paths:
1. Planned agent-initiated restarts (``gateway_restart`` tool -> control-socket ``request-restart``):
   persists ``<HERMES_HOME>/.restart_resume.json`` before ``request_restart`` waits for idle and
   exits (code 75 for systemd). On next boot (or late adapter reconnect), ``dispatch_restart_resumes``
   re-enters the exact session via ``SessionAuthority`` (``admit_route_wake``) or legacy fallback.
2. Unplanned interrupted turns (SIGTERM / crash / forced restart) under ``SessionAuthority``:
   when ``gateway.auto_resume_interrupted`` is enabled and the restart-loop breaker has not tripped,
   ``auto_resume_unknown_sessions`` resolves fresh ``unknown`` user admissions and schedules a
   continuation turn instead of pausing the chat behind ``/discard``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_process_hermes_home
from utils import atomic_json_write, is_truthy_value

logger = logging.getLogger("gateway.run")

RESTART_RESUME_FILENAME = ".restart_resume.json"
_SELF_RESTART_STATE_REL = Path("gateway") / "self_restart_loop.json"
_RESUME_TTL_SECONDS = 30 * 60
_DEFAULT_SELF_RESTART_MAX = 3
_DEFAULT_SELF_RESTART_WINDOW_S = 300
_MAX_STORED_SELF_RESTARTS = 20
_RESUMING_NOTICE_TEXT = "🔄 Resuming after restart..."
_TRANSIENT_REFUSAL_REASONS = frozenset({
    "runtime_draining",
    "storage_unavailable",
    "store_unavailable",
    "busy",
})

_RESUME_FILE_LOCK = threading.Lock()
_SELF_RESTART_LOCK = threading.Lock()


def _resume_display_metadata(reason: str = "") -> dict[str, str]:
    """Build valid ``automation_display_metadata`` for post-restart resume turns."""
    from gateway.response_filters import INTERNAL_NOTIFICATION_DISPLAY_KIND
    clean_reason = " ".join(str(reason or "").split())[:160]
    display_text = f"Resuming after restart ({clean_reason})" if clean_reason else "Resuming after restart"
    return {
        "display_kind": INTERNAL_NOTIFICATION_DISPLAY_KIND,
        "display_text": display_text,
    }


async def _send_resuming_notice(runner: Any, adapter: Any, source: Any) -> bool:
    """Send a brief user-visible 'Resuming after restart...' status message to the chat."""
    from gateway.config import Platform
    if adapter is None or source is None or getattr(source, "platform", None) == Platform.LOCAL:
        return False
    send_fn = getattr(adapter, "send", None)
    if not callable(send_fn):
        return False
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    if not chat_id:
        return False
    try:
        from gateway.run import _interim_metadata, _non_conversational_metadata
        metadata = None
        if hasattr(runner, "_thread_metadata_for_target"):
            metadata = runner._thread_metadata_for_target(
                source.platform, chat_id, getattr(source, "thread_id", None),
                chat_type=getattr(source, "chat_type", None), adapter=adapter,
            )
        send_metadata = _interim_metadata(_non_conversational_metadata(metadata, platform=source.platform))
        result = await send_fn(chat_id, _RESUMING_NOTICE_TEXT, metadata=send_metadata)
        if result is not None and getattr(result, "success", True) is False:
            logger.warning(
                "Post-restart resuming notice failed for %s:%s: %s",
                getattr(source.platform, "value", source.platform), chat_id,
                getattr(result, "error", None) or "send failed",
            )
            return False
        return True
    except Exception as exc:
        logger.warning(
            "Post-restart resuming notice error for %s:%s: %s",
            getattr(getattr(source, "platform", None), "value", getattr(source, "platform", "?")),
            chat_id, exc,
        )
        return False


def _load_gateway_section() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
        gw = cfg.get("gateway") if isinstance(cfg, dict) else None
        return gw if isinstance(gw, dict) else {}
    except Exception:
        return {}


def allow_agent_restart_enabled() -> bool:
    """True when ``gateway.allow_agent_restart`` is enabled in user config."""
    return is_truthy_value(_load_gateway_section().get("allow_agent_restart", False))


def auto_resume_interrupted_enabled() -> bool:
    """True when ``gateway.auto_resume_interrupted`` is enabled in user config."""
    return is_truthy_value(_load_gateway_section().get("auto_resume_interrupted", False))


def _self_restart_guard_limits() -> tuple[int, int]:
    section = _load_gateway_section().get("self_restart_guard")
    if not isinstance(section, dict):
        return _DEFAULT_SELF_RESTART_MAX, _DEFAULT_SELF_RESTART_WINDOW_S
    raw_max = section.get("max_restarts")
    raw_win = section.get("window_seconds")
    max_restarts = raw_max if isinstance(raw_max, int) and raw_max >= 0 else _DEFAULT_SELF_RESTART_MAX
    window_s = raw_win if isinstance(raw_win, int) and raw_win > 0 else _DEFAULT_SELF_RESTART_WINDOW_S
    return max_restarts, window_s


def restart_resume_marker_path(home: Optional[Path] = None) -> Path:
    return Path(home or get_process_hermes_home()) / RESTART_RESUME_FILENAME


def _self_restart_state_path(home: Optional[Path] = None) -> Path:
    return Path(home or get_process_hermes_home()) / _SELF_RESTART_STATE_REL


def check_and_record_self_restart(
    *,
    home: Optional[Path] = None,
    now: Optional[float] = None,
    max_restarts: Optional[int] = None,
    window_seconds: Optional[int] = None,
) -> tuple[bool, int, float]:
    """Rate-limit chained agent-initiated restarts.

    Returns ``(allowed, count_in_window, retry_after_seconds)``. ``max_restarts == 0`` disables.
    """
    cfg_max, cfg_win = _self_restart_guard_limits()
    limit = cfg_max if max_restarts is None else max_restarts
    window = cfg_win if window_seconds is None else max(1, window_seconds)
    ts = time.time() if now is None else now
    if limit <= 0:
        return True, 0, 0.0

    path = _self_restart_state_path(home)
    with _SELF_RESTART_LOCK:
        restarts: list[float] = []
        with contextlib.suppress(OSError, ValueError, TypeError):
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            restarts = [float(t) for t in raw.get("restarts", []) if isinstance(t, (int, float))]
        recent = sorted(t for t in restarts if t <= ts and ts - t <= window)
        if len(recent) >= limit:
            oldest = recent[0]
            retry_after = max(1.0, window - (ts - oldest))
            return False, len(recent), retry_after
        updated = (recent + [ts])[-_MAX_STORED_SELF_RESTARTS:]
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(path, {"restarts": updated}, indent=None)
        return True, len(updated), 0.0


def _read_resume_entries_locked(path: Path, now: float) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return []
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    fresh: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        requested_at = item.get("requested_at")
        if isinstance(requested_at, (int, float)) and now - float(requested_at) > _RESUME_TTL_SECONDS:
            continue
        fresh.append(item)
    return fresh


def _write_resume_entries_locked(path: Path, entries: list[dict[str, Any]]) -> None:
    if not entries:
        path.unlink(missing_ok=True)
        return
    atomic_json_write(path, {"entries": entries}, indent=None)


def record_restart_resume(entry: dict[str, Any], *, home: Optional[Path] = None) -> dict[str, Any]:
    """Persist a planned post-restart resume entry (deduped by ``session_key``)."""
    path = restart_resume_marker_path(home)
    now = time.time()
    normalized = {
        "session_key": str(entry.get("session_key") or "").strip(),
        "session_id": str(entry.get("session_id") or "").strip(),
        "platform": str(entry.get("platform") or "").strip().lower(),
        "chat_id": str(entry.get("chat_id") or "").strip(),
        "chat_type": str(entry.get("chat_type") or "dm").strip(),
        "thread_id": str(entry["thread_id"]).strip() if entry.get("thread_id") else None,
        "user_id": str(entry["user_id"]).strip() if entry.get("user_id") else None,
        "user_name": str(entry["user_name"]).strip() if entry.get("user_name") else None,
        "profile": str(entry["profile"]).strip() if entry.get("profile") else None,
        "transport_profile": str(entry["transport_profile"]).strip() if entry.get("transport_profile") else None,
        "reason": str(entry.get("reason") or "").strip()[:500],
        "resume_prompt": str(entry.get("resume_prompt") or "").strip()[:4000],
        "requested_at": float(entry.get("requested_at") or now),
    }
    with _RESUME_FILE_LOCK:
        entries = _read_resume_entries_locked(path, now)
        key = normalized["session_key"]
        if key:
            entries = [e for e in entries if e.get("session_key") != key]
        entries.append(normalized)
        _write_resume_entries_locked(path, entries)
    return normalized


def _build_planned_resume_text(entry: dict[str, Any]) -> str:
    reason = str(entry.get("reason") or "").strip()
    prompt = str(entry.get("resume_prompt") or "").strip()
    reason_part = f" (reason: {reason})" if reason else ""
    header = (
        f"[System note: The gateway just finished the restart you requested{reason_part} "
        "and is now back online in the same session. Continue below without triggering "
        "another gateway restart unless strictly necessary.]"
    )
    if prompt:
        return f"{header}\n\n{prompt}"
    return (
        f"{header}\n\n"
        "The gateway restart completed cleanly. Verify whatever change you restarted for "
        "and report back to the user."
    )


def _build_interrupted_resume_text(interrupted_preview: str = "") -> str:
    header = (
        "[System note: The previous turn was interrupted by a gateway restart and the gateway "
        "is now back online. Review the conversation history carefully — do NOT re-run "
        "side-effecting tool calls whose results are already recorded in the history. "
        "Continue and complete the interrupted task (or briefly report what already finished "
        "and what remains).]"
    )
    preview = interrupted_preview.strip()
    if preview:
        return f"{header}\n\nInterrupted user request:\n{preview[:2000]}"
    return header


def _resolve_resume_source(runner: Any, entry: dict[str, Any]):
    from gateway.config import Platform
    from gateway.session import SessionSource

    session_key = str(entry.get("session_key") or "").strip()
    store = getattr(runner, "session_store", None)
    if session_key and store is not None:
        with contextlib.suppress(Exception):
            with store._lock:
                store._ensure_loaded_locked()
                stored = store._entries.get(session_key)
            if stored is not None and getattr(stored, "origin", None) is not None:
                return runner._restored_source(stored)

    platform_str = str(entry.get("platform") or "").strip().lower()
    chat_id = str(entry.get("chat_id") or "").strip()
    if not platform_str or not chat_id:
        return None
    try:
        platform = Platform(platform_str)
    except ValueError:
        return None
    source = SessionSource(
        platform=platform,
        chat_id=chat_id,
        chat_type=str(entry.get("chat_type") or "dm"),
        thread_id=entry.get("thread_id") or None,
        user_id=entry.get("user_id") or None,
        user_name=entry.get("user_name") or None,
        profile=entry.get("profile") or None,
    )
    transport_profile = entry.get("transport_profile") or entry.get("profile")
    if transport_profile:
        with contextlib.suppress(Exception):
            from gateway.session_identity import restore_identity
            restore_identity(source, transport_profile=transport_profile)
    return source


async def dispatch_restart_resumes(runner: Any, *, platform: Any = None, home: Optional[Path] = None) -> int:
    """Dispatch planned ``.restart_resume.json`` continuations once adapters are connected."""
    from gateway.delivery import prime_revived_egress
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.session_automation import admit_route_wake

    path = restart_resume_marker_path(home)
    now = time.time()
    with _RESUME_FILE_LOCK:
        entries = _read_resume_entries_locked(path, now)
        if not entries:
            if path.exists():
                path.unlink(missing_ok=True)
            return 0

    platform_filter = getattr(platform, "value", platform)
    if isinstance(platform_filter, str):
        platform_filter = platform_filter.strip().lower()

    keep: list[dict[str, Any]] = []
    dispatched = 0
    for entry in entries:
        entry_platform = str(entry.get("platform") or "").strip().lower()
        if platform_filter and entry_platform != platform_filter:
            keep.append(entry)
            continue
        source = _resolve_resume_source(runner, entry)
        if source is None:
            logger.warning("Dropping malformed restart-resume entry (no valid route): %s", entry.get("session_key"))
            continue
        adapter = runner._delivery_adapter_for(source)
        if adapter is None:
            logger.info("Deferring restart-resume for %s: adapter %s not ready yet",
                        entry.get("session_key") or source.chat_id, source.platform.value)
            keep.append(entry)
            continue
        session_key = str(entry.get("session_key") or runner._session_key_for_source(source))
        if not runner._resume_owner_authorized(session_key, source):
            logger.warning("Dropping restart-resume for %s: owner no longer authorized", session_key)
            continue

        text = _build_planned_resume_text(entry)
        display_meta = _resume_display_metadata(entry.get("reason", ""))
        try:
            from contextlib import nullcontext
            scope = nullcontext()
            with contextlib.suppress(Exception):
                from gateway.run import _async_profile_runtime_scope
                profile_home = runner._resolve_profile_home_for_source(source)
                if profile_home is not None:
                    scope = _async_profile_runtime_scope(profile_home)

            async with scope:
                admitted = await admit_route_wake(
                    runner, adapter, source, text, producer="restart_resume",
                    metadata=display_meta,
                )
                if not admitted:
                    event = MessageEvent(
                        text=text, message_type=MessageType.TEXT, source=source, internal=True,
                        metadata=dict(display_meta),
                    )
                    prime_revived_egress(adapter, event)
                    task = asyncio.create_task(adapter.handle_message(event))
                    if hasattr(runner, "_retain_background_task"):
                        runner._retain_background_task(task)
                await _send_resuming_notice(runner, adapter, source)
            dispatched += 1
            logger.info("Dispatched post-restart resume for session %s (%s:%s)",
                        session_key, source.platform.value, source.chat_id)
        except Exception as exc:
            from persistence.core.errors import AuthorityRefusal
            if isinstance(exc, AuthorityRefusal) and getattr(exc, "reason", None) not in _TRANSIENT_REFUSAL_REASONS:
                logger.warning(
                    "Dropping post-restart resume for %s after permanent refusal (%s): %s",
                    session_key, getattr(exc, "reason", "unknown"), exc,
                )
            else:
                logger.warning("Failed dispatching post-restart resume for %s: %s", session_key, exc, exc_info=True)
                keep.append(entry)

    with _RESUME_FILE_LOCK:
        # Merge with any brand-new entries written concurrently (different requested_at).
        current = _read_resume_entries_locked(path, time.time())
        seen_keys = {e.get("session_key") for e in entries}
        concurrent_new = [e for e in current if e.get("session_key") not in seen_keys]
        _write_resume_entries_locked(path, keep + concurrent_new)
    return dispatched


def _extract_unknown_prompt_preview(unknown_rows: list[dict[str, Any]]) -> str:
    for row in reversed(unknown_rows):
        payload = row.get("payload") or {}
        if isinstance(payload.get("text"), str) and payload["text"].strip():
            return payload["text"].strip()
        native = payload.get("native_text_v1")
        if isinstance(native, dict):
            evt = native.get("event")
            if isinstance(evt, dict) and isinstance(evt.get("text"), str) and evt["text"].strip():
                return evt["text"].strip()
    return ""


async def auto_resume_unknown_sessions(
    runner: Any,
    authority: Any,
    bindings: list[tuple[str, Any, Any]],
    outcome: dict[str, str],
) -> list[str]:
    """Resolve fresh ``unknown`` turns left by an abrupt restart/crash and queue a continuation turn.

    Opt-in via ``gateway.auto_resume_interrupted: true`` and protected by ``restart_loop_guard``.
    Runs right after ``authority.recover_native_sessions(bindings)``, which already validated each
    route and published ``LiveSession`` entries for every ``unknown_execution`` session.
    """
    if not auto_resume_interrupted_enabled():
        return []
    unknown_bindings = [
        (sid, origin, adapter) for sid, origin, adapter in bindings
        if outcome.get(sid) == "unknown_execution" and adapter is not None
    ]
    if not unknown_bindings:
        return []

    try:
        from gateway import restart_loop_guard as guard
        max_restarts, window, max_gap = runner._restart_loop_guard_config()
        if guard.check_and_record(max_restarts, window, max_gap_seconds=max_gap):
            logger.warning("Restart-loop breaker tripped; leaving %d unknown session(s) paused behind /discard",
                           len(unknown_bindings))
            return []
    except Exception:
        logger.debug("Restart-loop guard check failed in auto_resume_unknown_sessions", exc_info=True)

    from gateway.run import _auto_continue_freshness_window, _is_fresh_gateway_interruption
    from gateway.session_authority import admission_row
    from gateway.session_automation import admit_route_wake
    from gateway.session_contract import SessionRef
    from gateway.session_persistence import authority_persistence

    window_secs = _auto_continue_freshness_window()
    store = authority_persistence(authority)
    if store is None:
        return []

    resumed: list[str] = []
    for sid, origin, adapter in unknown_bindings:
        live = authority.sessions.get(sid)
        if live is None:
            continue
        source = live.source or origin
        session_key = live.route or runner._session_key_for_source(source)
        if not runner._resume_owner_authorized(session_key, source):
            continue
        rows = [admission_row(r) for r in await asyncio.to_thread(store.admissions.list, session_id=sid, pending_only=False)]
        unknown_rows = [r for r in rows if r.get("status") == "unknown"]
        if not unknown_rows:
            continue
        newest_ts = None
        last_payload = unknown_rows[-1].get("payload") or {}
        if isinstance(last_payload.get("native_text_v1"), dict):
            raw_ts = last_payload["native_text_v1"].get("timestamp")
            if isinstance(raw_ts, str) and raw_ts and not raw_ts.startswith("1970-01-01"):
                newest_ts = raw_ts
        if newest_ts is None and getattr(runner, "session_store", None) is not None:
            with contextlib.suppress(Exception):
                entry = runner.session_store._entries.get(session_key)
                newest_ts = getattr(entry, "updated_at", None) if entry is not None else None
        if not _is_fresh_gateway_interruption(newest_ts, window_secs=window_secs):
            logger.info("Skipping auto-resume of stale unknown session %s", sid)
            continue

        preview = _extract_unknown_prompt_preview(unknown_rows)
        ref = SessionRef(authority.profile_id, sid)
        resolved_all = True
        for row in unknown_rows:
            try:
                await authority.resolve_unknown_as_owner(
                    ref, row["admission_id"], row["generation"],
                    notice="Gateway restarted while this turn was running; automatically resuming.",
                )
            except Exception as exc:
                logger.warning("Could not resolve unknown admission %s on %s: %s", row.get("admission_id"), sid, exc)
                resolved_all = False
                break
        if not resolved_all:
            continue

        # If a planned self-restart resume marker already targets this session, let
        # dispatch_restart_resumes() deliver its explicit resume_prompt instead of double-waking.
        with _RESUME_FILE_LOCK:
            planned_keys = {e.get("session_key") for e in _read_resume_entries_locked(restart_resume_marker_path(), time.time())}
        if session_key and session_key in planned_keys:
            outcome[sid] = "planned_resume"
            continue

        try:
            prompt = _build_interrupted_resume_text(preview)
            admitted = await admit_route_wake(
                runner, adapter, source, prompt, producer="interrupted_auto_resume",
                metadata=_resume_display_metadata(),
            )
            if admitted:
                await _send_resuming_notice(runner, adapter, source)
                outcome[sid] = "auto_resumed"
                resumed.append(sid)
                logger.info("Auto-resumed interrupted session %s (%s)", sid, session_key)
        except Exception as exc:
            logger.warning("Failed scheduling auto-resume wake for %s: %s", sid, exc, exc_info=True)
    return resumed
