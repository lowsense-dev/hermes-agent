"""Agent-callable graceful gateway restart tool with optional post-restart session resume.

Rather than relaxing the terminal/code-execution self-kill guards (which would SIGTERM the active
turn mid-tool or deadlock ``restart_when_idle``), this tool sends a ``request-restart`` control
verb over the local gateway control socket (``~/.hermes/gateway.sock``). The gateway waits until
the current turn finishes cleanly, writes ``.restart_resume.json`` when ``resume=True``, exits with
code 75 for the supervisor (systemd/launchd) to relaunch, and automatically resumes this session.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from tools.registry import registry

logger = logging.getLogger(__name__)

GATEWAY_RESTART_SCHEMA = {
    "name": "gateway_restart",
    "description": (
        "Gracefully restart the Hermes messaging gateway after your current turn finishes cleanly "
        "(zero interruption, zero deadlock). Use this instead of trying to run `systemctl restart` "
        "or `hermes gateway restart` in `terminal` (which are blocked). When `resume=true` (default), "
        "the restarted gateway automatically resumes THIS conversation with your `resume_prompt` "
        "once Telegram reconnects."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Short reason for the restart (e.g. 'Applied code or config changes').",
            },
            "resume": {
                "type": "boolean",
                "description": (
                    "If true (default), automatically resume this session after the gateway restarts "
                    "so you can verify changes and continue working."
                ),
            },
            "resume_prompt": {
                "type": "string",
                "description": (
                    "Instructions/context to hand to yourself after the restart (what to verify, "
                    "next step, or what to report to the user)."
                ),
            },
            "notify": {
                "type": "boolean",
                "description": (
                    "Send a standalone 'Gateway restarted' status message on boot. Defaults to "
                    "false when resume=true (since your resumed turn will reply directly) and true "
                    "when resume=false."
                ),
            },
        },
        "required": ["reason"],
    },
}


def check_gateway_restart_requirements() -> bool:
    """Available only when explicitly enabled in config AND a live gateway control socket exists."""
    try:
        from gateway.control_socket import resolve_client_socket_path
        from gateway.restart_resume import allow_agent_restart_enabled
        from hermes_constants import get_process_hermes_home

        if not allow_agent_restart_enabled():
            return False
        return resolve_client_socket_path(get_process_hermes_home()) is not None
    except Exception:
        return False


def gateway_restart_tool(
    reason: str,
    resume: bool = True,
    resume_prompt: str = "",
    notify: Optional[bool] = None,
) -> str:
    """Schedule a graceful restart-when-idle via the gateway control socket."""
    try:
        from agent.delegation_context import is_delegated_child_context
        if is_delegated_child_context():
            return json.dumps({
                "ok": False,
                "error": "Delegated subagents cannot restart the gateway. Report back to the parent agent.",
            }, ensure_ascii=False)
    except Exception:
        pass

    from gateway.control_socket import request_gateway_restart
    from gateway.restart_resume import allow_agent_restart_enabled
    from gateway.session_context import get_session_env
    from hermes_constants import get_process_hermes_home

    if not allow_agent_restart_enabled():
        return json.dumps({
            "ok": False,
            "error": "Agent-initiated gateway restart is disabled (set gateway.allow_agent_restart: true in config.yaml).",
        }, ensure_ascii=False)

    should_resume = bool(resume)
    should_notify = (not should_resume) if notify is None else bool(notify)

    params: dict[str, Any] = {
        "reason": str(reason or "").strip()[:500],
        "resume": should_resume,
        "resume_prompt": str(resume_prompt or "").strip()[:4000],
        "notify": should_notify,
        "session_key": get_session_env("HERMES_SESSION_KEY", ""),
        "session_id": get_session_env("HERMES_SESSION_ID", ""),
        "platform": get_session_env("HERMES_SESSION_PLATFORM", ""),
        "chat_id": get_session_env("HERMES_SESSION_CHAT_ID", ""),
        "chat_type": get_session_env("HERMES_SESSION_CHAT_TYPE", ""),
        "thread_id": get_session_env("HERMES_SESSION_THREAD_ID", ""),
        "user_id": get_session_env("HERMES_SESSION_USER_ID", ""),
        "user_name": get_session_env("HERMES_SESSION_USER_NAME", ""),
        "profile": get_session_env("HERMES_SESSION_PROFILE", ""),
    }

    result = request_gateway_restart(get_process_hermes_home(), params=params, timeout=5.0)
    if result is None:
        return json.dumps({
            "ok": False,
            "error": "Gateway control socket did not answer request-restart (is the gateway running and updated?).",
        }, ensure_ascii=False)

    if not result.get("accepted"):
        return json.dumps({"ok": False, **result}, ensure_ascii=False)

    return json.dumps({
        "ok": True,
        **result,
        "instruction": (
            "Gateway restart is now scheduled (mode: when_idle). Finish your current response "
            "briefly and cleanly right now — do NOT call more long tools or run restart commands "
            "in terminal. The gateway will restart as soon as this turn ends"
            + (" and automatically resume this session with your resume_prompt once back online."
               if result.get("will_resume") else ".")
        ),
    }, ensure_ascii=False)


registry.register(
    name="gateway_restart",
    toolset="gateway_control",
    schema=GATEWAY_RESTART_SCHEMA,
    handler=lambda args, **kw: gateway_restart_tool(
        reason=args.get("reason", ""),
        resume=args.get("resume", True),
        resume_prompt=args.get("resume_prompt", ""),
        notify=args.get("notify"),
    ),
    check_fn=check_gateway_restart_requirements,
    emoji="🔄",
)
