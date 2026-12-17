"""Optional native macOS non-activating HUD controller (`bin/ugsot_overlay`)."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Callable

from agent.screen import PROJECT_ROOT

DEFAULT_OVERLAY_BIN = PROJECT_ROOT / "bin" / "ugsot_overlay"


class HudController:
    """Manages an optional `ugsot_overlay` floating panel subprocess."""

    def __init__(
        self,
        *,
        overlay_bin: Path | None = None,
        on_stop: Callable[[], None] | None = None,
    ) -> None:
        self.overlay_bin = Path(overlay_bin or DEFAULT_OVERLAY_BIN)
        self.on_stop = on_stop
        self._proc: subprocess.Popen[str] | None = None
        self._paused = threading.Event()
        self._reader_thread: threading.Thread | None = None

    @property
    def is_paused(self) -> bool:
        """Return True if the user clicked Pause on the HUD."""
        return self._paused.is_set()

    def start(self) -> bool:
        """Launch `ugsot_overlay` if binary exists; return True if started."""
        if not self.overlay_bin.exists() or not os.access(self.overlay_bin, os.X_OK):
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True

        self._proc = subprocess.Popen(
            [str(self.overlay_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader_thread = threading.Thread(target=self._read_events, daemon=True)
        self._reader_thread.start()
        return True

    def _read_events(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for raw_line in proc.stdout:
            cmd = raw_line.strip()
            if cmd == "CMD\tPAUSE":
                self._paused.set()
            elif cmd == "CMD\tRESUME":
                self._paused.clear()
            elif cmd == "CMD\tSTOP":
                self._paused.clear()
                if self.on_stop is not None:
                    self.on_stop()

    def update(self, state: str, detail: str = "") -> None:
        """Push a state/step update to the HUD panel."""
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return
        safe_state = state.replace("\t", " ").replace("\n", " ").strip()
        safe_detail = detail.replace("\t", " ").replace("\n", " ").strip()[:100]
        try:
            proc.stdin.write(f"status\t{safe_state}\t{safe_detail}\n")
            proc.stdin.flush()
        except OSError:
            pass

    def wait_if_paused(
        self, stop_check: Callable[[], None] | None = None, poll_s: float = 0.1
    ) -> None:
        """Block cleanly while HUD Pause is active, checking emergency stop."""
        while self._paused.is_set():
            if stop_check is not None:
                stop_check()
            self._paused.wait(timeout=poll_s)
            if not self._paused.is_set():
                break

    def close(self) -> None:
        """Close the HUD subprocess cleanly."""
        self._paused.clear()
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=1.0)
        except Exception:
            proc.kill()
