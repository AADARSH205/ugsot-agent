"""Background TransportAdapter abstraction (Tier 1 CDP, Tier 2 PID/AX, Tier 3 Idle-Yield) and App Nap guard."""

from __future__ import annotations

import subprocess
import time
from abc import ABC, abstractmethod
from typing import Any, Callable


class AppNapGuard:
    """Prevent macOS App Nap while an automation job is actively running."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> AppNapGuard:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

    def start(self) -> None:
        if self._proc is not None:
            return
        try:
            self._proc = subprocess.Popen(
                ["caffeinate", "-dimsu", "-w", str(self.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._proc = None

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
            self._proc = None


class TransportAdapter(ABC):
    """Unified interface for background window capture and non-intrusive input."""

    tier_name: str = "unknown"

    @abstractmethod
    def is_target_ready(self) -> bool:
        """Return True if the target window is visible/unminimized and ready."""

    @abstractmethod
    def capture_window(self) -> Any:
        """Capture ONLY the target window (window-relative)."""

    @abstractmethod
    def click(self, x: int, y: int, *, clicks: int = 1) -> None:
        """Dispatch a click at window/screen coordinates."""

    @abstractmethod
    def type_text(self, text: str) -> None:
        """Type or paste text into the target window."""


class Tier2PidTransport(TransportAdapter):
    """True background native transport: ScreenCaptureKit window capture + PID-targeted events."""

    tier_name = "tier_2_pid"

    def __init__(self, monitor: Any, pid: int | None = None) -> None:
        self.monitor = monitor
        self.pid = pid

    def is_target_ready(self) -> bool:
        return self.monitor.get_window_bounds() is not None

    def capture_window(self) -> Any:
        return self.monitor.capture_live_frame()

    def click(self, x: int, y: int, *, clicks: int = 1) -> None:
        self.monitor.click_at(x, y, clicks=clicks)

    def type_text(self, text: str) -> None:
        self.monitor.paste_text(text)


class Tier3IdleYieldTransport(TransportAdapter):
    """Background capture + user-activity idle-yield guard before micro-actions."""

    tier_name = "tier_3_idle_yield"

    def __init__(
        self,
        monitor: Any,
        *,
        idle_threshold_ms: int = 1200,
        max_wait_ms: int = 10000,
        idle_seconds_fn: Callable[[], float] | None = None,
    ) -> None:
        self.monitor = monitor
        self.idle_threshold_ms = idle_threshold_ms
        self.max_wait_ms = max_wait_ms
        self._idle_seconds_fn = idle_seconds_fn or self._default_idle_seconds

    @staticmethod
    def _default_idle_seconds() -> float:
        try:
            import Quartz  # type: ignore

            return min(
                Quartz.CGEventSourceSecondsSinceLastEventType(
                    Quartz.kCGEventSourceStateCombinedSessionState,
                    Quartz.kCGEventMouseMoved,
                ),
                Quartz.CGEventSourceSecondsSinceLastEventType(
                    Quartz.kCGEventSourceStateCombinedSessionState,
                    Quartz.kCGEventKeyDown,
                ),
                Quartz.CGEventSourceSecondsSinceLastEventType(
                    Quartz.kCGEventSourceStateCombinedSessionState,
                    Quartz.kCGEventLeftMouseDown,
                ),
            )
        except Exception:
            return 999.0

    def wait_until_user_idle(self) -> bool:
        deadline = time.monotonic() + (self.max_wait_ms / 1000.0)
        threshold_s = self.idle_threshold_ms / 1000.0
        while time.monotonic() < deadline:
            if self._idle_seconds_fn() >= threshold_s:
                return True
            time.sleep(0.1)
        return False

    def is_target_ready(self) -> bool:
        return self.monitor.get_window_bounds() is not None

    def capture_window(self) -> Any:
        return self.monitor.capture_live_frame()

    def click(self, x: int, y: int, *, clicks: int = 1) -> None:
        self.wait_until_user_idle()
        self.monitor.click_at(x, y, clicks=clicks)

    def type_text(self, text: str) -> None:
        self.wait_until_user_idle()
        self.monitor.paste_text(text)


def select_best_transport(
    monitor: Any,
    *,
    preferred_tier: str = "",
) -> TransportAdapter:
    """Select the highest-working background transport tier."""
    if preferred_tier == "tier_2_pid":
        return Tier2PidTransport(monitor)
    return Tier3IdleYieldTransport(monitor)
