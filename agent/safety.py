"""Action parsing, safety guardrails, and emergency stop controls."""

from __future__ import annotations

import json
import re
import signal
import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal

ActionType = Literal["click", "scroll", "paste_code", "key", "done", "ask_user"]
KeyType = Literal["return", "tab", "esc", "selectall", "backspace"]

VALID_ACTIONS: tuple[str, ...] = ("click", "scroll", "paste_code", "key", "done", "ask_user")
VALID_KEYS: tuple[str, ...] = ("return", "tab", "esc", "selectall", "backspace")


class ActionParseError(ValueError):
    """Raised when model output cannot be parsed into a valid AgentAction."""


class EmergencyStopError(RuntimeError):
    """Raised immediately when an emergency stop condition is triggered."""


@dataclass(frozen=True)
class DangerZone:
    """Screen bounding box representing an irreversible UI button."""

    name: str
    x: int
    y: int
    half_width: int = 45
    half_height: int = 22

    def contains(self, px: int, py: int) -> bool:
        """Return True if (px, py) falls inside this danger zone."""
        return abs(px - self.x) <= self.half_width and abs(py - self.y) <= self.half_height


DEFAULT_DANGER_ZONES: tuple[DangerZone, ...] = (
    DangerZone(name="Finish assessment", x=1178, y=161, half_width=70, half_height=22),
    DangerZone(
        name="Finish assessment (window-local)", x=1178, y=131, half_width=70, half_height=22
    ),
    DangerZone(name="Modal confirm Finish", x=825, y=505, half_width=50, half_height=24),
    DangerZone(
        name="Modal confirm Finish (window-local)", x=825, y=476, half_width=50, half_height=24
    ),
)

_AUTH_BYPASS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bbypass\s+(?:login|auth|authentication|2fa|mfa|captcha|security)\b", re.I),
    re.compile(r"\bskip\s+(?:login|auth|authentication|2fa|mfa|verification)\b", re.I),
    re.compile(r"\bsolve\s+(?:the\s+)?captcha\b", re.I),
    re.compile(
        r"\b(?:crack|bruteforce|brute-force|spoof|steal)\s+(?:password|token|session|auth)\b", re.I
    ),
    re.compile(r"\bdisable\s+(?:security|guard|proctoring|lock)\b", re.I),
)

_AUTH_REQUIRED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:login|sign[\s-]?in|authentication)\s+required\b", re.I),
    re.compile(r"\b(?:enter|type)\s+(?:password|otp|2fa|verification\s+code)\b", re.I),
    re.compile(r"\bcaptcha\s+(?:detected|present|required|gate)\b", re.I),
)

_FINAL_SUBMIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfinish\s+assessment\b", re.I),
    re.compile(r"\bsubmit\s+all\b", re.I),
    re.compile(r"\bfinal\s+submi(?:t|ssion)\b", re.I),
    re.compile(
        r"\bsubmit\s+(?:the\s+)?(?:entire|whole|full)\s+(?:assessment|exam|test|quiz)\b", re.I
    ),
    re.compile(r"\bsubmit\s+(?:assessment|exam|quiz)\b", re.I),
    re.compile(r"\bend\s+(?:assessment|exam|test)\b", re.I),
    re.compile(r"\bfinish\s+(?:and\s+)?submit\b", re.I),
    re.compile(r"\bconfirm\s+finish\b", re.I),
)


@dataclass(frozen=True)
class AgentAction:
    """Validated structured action emitted by the Vision or DOM planner."""

    thought: str
    action: ActionType
    x: int = 0
    y: int = 0
    dy: int = 0
    code: str = ""
    key: str = ""
    status: str = ""
    wait_ms: int | None = None


@dataclass(frozen=True)
class GuardrailDecision:
    """Outcome of checking a proposed AgentAction against safety rules."""

    allowed: bool
    requires_confirmation: bool = False
    force_ask_user: bool = False
    reason: str = ""


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1]
    return text


def _coerce_int(value: Any, field_name: str, default: int = 0) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ActionParseError(f"Field '{field_name}' must be an integer, got bool")
    try:
        return int(round(float(value)))
    except (TypeError, ValueError) as exc:
        raise ActionParseError(f"Field '{field_name}' must be an integer, got {value!r}") from exc


def _parse_payload(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, str):
        cleaned = _strip_json_fences(raw)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ActionParseError(f"Invalid JSON action payload: {exc}") from exc
    elif isinstance(raw, dict):
        payload = raw
    else:
        raise ActionParseError(f"Expected str or dict for action payload, got {type(raw).__name__}")

    if not isinstance(payload, dict):
        raise ActionParseError("Action payload JSON root must be an object")
    return payload


def parse_agent_action(raw: str | dict[str, Any]) -> AgentAction:
    """Parse and validate a JSON string or dict into an AgentAction."""
    payload = _parse_payload(raw)

    action_val = str(payload.get("action", "")).strip()
    if action_val not in VALID_ACTIONS:
        raise ActionParseError(
            f"Invalid action {action_val!r}; expected one of {', '.join(VALID_ACTIONS)}"
        )

    thought = str(payload.get("thought", "") or "")
    x = _coerce_int(payload.get("x"), "x", default=0)
    y = _coerce_int(payload.get("y"), "y", default=0)
    dy = _coerce_int(payload.get("dy"), "dy", default=0)
    code = "" if payload.get("code") is None else str(payload.get("code"))
    key = "" if payload.get("key") is None else str(payload.get("key")).strip().lower()
    status = "" if payload.get("status") is None else str(payload.get("status"))
    raw_wait = payload.get("wait_ms")
    wait_ms: int | None = (
        None if raw_wait in (None, "") else max(0, _coerce_int(raw_wait, "wait_ms", 0))
    )

    if action_val == "key":
        if key not in VALID_KEYS:
            raise ActionParseError(
                f"Action 'key' requires key in {', '.join(VALID_KEYS)}, got {key!r}"
            )
    if action_val == "paste_code" and not code.strip():
        raise ActionParseError("Action 'paste_code' requires a non-empty 'code' string")

    return AgentAction(
        thought=thought,
        action=action_val,  # type: ignore[arg-type]
        x=x,
        y=y,
        dy=dy,
        code=code,
        key=key,
        status=status,
        wait_ms=wait_ms,
    )


def parse_agent_actions(raw: str | dict[str, Any]) -> list[AgentAction]:
    """Parse either a single-action payload or a batched `actions` payload into a list."""
    payload = _parse_payload(raw)
    if "actions" in payload and isinstance(payload["actions"], list):
        items = payload["actions"]
        if not items:
            raise ActionParseError("'actions' list must not be empty")
        top_thought = str(payload.get("thought", "") or "")
        top_status = str(payload.get("status", "") or "")
        parsed: list[AgentAction] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ActionParseError(f"actions[{idx}] must be an object")
            merged = dict(item)
            if not merged.get("thought") and top_thought:
                merged["thought"] = top_thought
            if not merged.get("status") and top_status:
                merged["status"] = top_status
            parsed.append(parse_agent_action(merged))
        return parsed
    return [parse_agent_action(payload)]


def detect_auth_guard(action: AgentAction, page_text: str = "") -> str | None:
    """Return a reason string if an action tries to bypass auth or hits a login gate."""
    combined = "\n".join(part for part in (action.thought, action.status, action.code) if part)
    for pattern in _AUTH_BYPASS_PATTERNS:
        if pattern.search(combined):
            return f"Blocked potential authentication/security bypass: matched '{pattern.pattern}'"

    if action.action in ("click", "paste_code", "key"):
        context = "\n".join(part for part in (action.thought, action.status, page_text) if part)
        for pattern in _AUTH_REQUIRED_PATTERNS:
            if pattern.search(context):
                return "Authentication or verification gate detected; user must sign in manually"
    return None


_NON_SUBMIT_REFERENCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:before|not|not\s+yet|without|avoid|do\s+not\s+click|don't\s+click|"
        r"stop\s+before|prior\s+to|until|rather\s+than|left\s+of|next\s+to|instead\s+of)\s+"
        r"(?:clicking\s+)?(?:the\s+)?(?:finish\s+assessment|submit\s+all|final\s+submi(?:t|ssion)|"
        r"submit\s+(?:assessment|exam|quiz)|end\s+(?:assessment|exam|test))\b",
        re.I,
    ),
)


def detect_final_submission(
    action: AgentAction,
    danger_zones: tuple[DangerZone, ...] | list[DangerZone] = DEFAULT_DANGER_ZONES,
    target_label: str = "",
) -> str | None:
    """Return a reason string if the action targets an irreversible final submission."""
    if action.action != "click":
        return None

    for zone in danger_zones:
        if zone.contains(action.x, action.y):
            return f"Click at ({action.x}, {action.y}) targets irreversible '{zone.name}' zone"

    if target_label:
        for pattern in _FINAL_SUBMIT_PATTERNS:
            if pattern.search(target_label):
                return f"Irreversible final submission intent detected ({pattern.pattern})"

    for field_text in (action.status, action.thought):
        if not field_text:
            continue
        cleaned = field_text
        for ref_pat in _NON_SUBMIT_REFERENCE_PATTERNS:
            cleaned = ref_pat.sub("", cleaned)
        for pattern in _FINAL_SUBMIT_PATTERNS:
            if pattern.search(cleaned):
                return f"Irreversible final submission intent detected ({pattern.pattern})"

    return None


def evaluate_action_safety(
    action: AgentAction,
    *,
    auto_submit: bool = False,
    danger_zones: tuple[DangerZone, ...] | list[DangerZone] = DEFAULT_DANGER_ZONES,
    target_label: str = "",
    page_text: str = "",
) -> GuardrailDecision:
    """Evaluate a proposed action against mandatory security and final-submit guardrails."""
    auth_reason = detect_auth_guard(action, page_text=page_text)
    if auth_reason:
        return GuardrailDecision(
            allowed=False,
            requires_confirmation=False,
            force_ask_user=True,
            reason=auth_reason,
        )

    final_reason = detect_final_submission(
        action,
        danger_zones=danger_zones,
        target_label=target_label,
    )
    if final_reason and not auto_submit:
        return GuardrailDecision(
            allowed=False,
            requires_confirmation=True,
            force_ask_user=False,
            reason=final_reason,
        )

    return GuardrailDecision(allowed=True)


def check_emergency_corner(
    mouse_pos: tuple[float, float],
    corner_threshold: float = 5.0,
) -> None:
    """Raise EmergencyStopError if cursor is moved into the top-left panic corner."""
    x, y = mouse_pos
    if x <= corner_threshold and y <= corner_threshold:
        raise EmergencyStopError(
            f"Emergency stop triggered: mouse moved to top-left corner ({x:.1f}, {y:.1f})"
        )


class EmergencyStopMonitor:
    """Tracks Ctrl+C (SIGINT), foreground-app drift, and top-left mouse hot-corner."""

    def __init__(self, corner_threshold: float = 5.0) -> None:
        self.corner_threshold = corner_threshold
        self._stop_event = threading.Event()
        self._stop_reason = ""
        self._previous_handler: Any = None
        self._installed = False

    @property
    def triggered(self) -> bool:
        """Return True if an emergency stop has been requested."""
        return self._stop_event.is_set()

    def trigger(self, reason: str) -> None:
        """Mark the monitor as triggered with a human-readable reason."""
        if not self._stop_reason:
            self._stop_reason = reason
        self._stop_event.set()

    def install_signal_handler(self) -> None:
        """Install SIGINT handler in the main thread so Ctrl+C trips immediately."""
        if self._installed or threading.current_thread() is not threading.main_thread():
            return
        self._previous_handler = signal.getsignal(signal.SIGINT)

        def _handle_sigint(signum: int, frame: Any) -> None:  # noqa: ARG001
            self.trigger("Emergency stop triggered by Ctrl+C (SIGINT)")
            raise EmergencyStopError(self._stop_reason)

        signal.signal(signal.SIGINT, _handle_sigint)
        self._installed = True

    def restore_signal_handler(self) -> None:
        """Restore the original SIGINT handler if installed."""
        if self._installed and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self._previous_handler)
            self._installed = False

    def assert_safe(
        self,
        *,
        get_mouse_pos: Callable[[], tuple[float, float]] | None = None,
        verify_foreground: Callable[[], Any] | None = None,
    ) -> None:
        """Verify all emergency stop conditions; raise EmergencyStopError on any breach."""
        if self._stop_event.is_set():
            raise EmergencyStopError(self._stop_reason or "Emergency stop triggered")

        if verify_foreground is not None:
            try:
                verify_foreground()
            except Exception as exc:
                self.trigger(str(exc))
                raise EmergencyStopError(str(exc)) from exc

        if get_mouse_pos is not None:
            pos = get_mouse_pos()
            try:
                check_emergency_corner(pos, corner_threshold=self.corner_threshold)
            except EmergencyStopError as exc:
                self.trigger(str(exc))
                raise
