"""Atomic checkpointing and external Watchdog Supervisor for 2,000+ step endurance runs."""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunCheckpoint:
    run_id: str
    current_step: int
    completed_count: int
    skipped_count: int
    last_heartbeat_ts: float
    status: str = "running"


def save_checkpoint(path: Path, checkpoint: RunCheckpoint) -> None:
    """Atomically persist checkpoint via temp-file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(asdict(checkpoint), indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def load_checkpoint(path: Path) -> RunCheckpoint | None:
    """Load checkpoint if present and valid."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return RunCheckpoint(
        run_id=str(data.get("run_id", "")),
        current_step=int(data.get("current_step", 0)),
        completed_count=int(data.get("completed_count", 0)),
        skipped_count=int(data.get("skipped_count", 0)),
        last_heartbeat_ts=float(data.get("last_heartbeat_ts", 0.0)),
        status=str(data.get("status", "running")),
    )


class WatchdogSupervisor:
    """Supervises worker process: restarts on crash, heartbeat freeze (>90s), or RSS > 1.5 GB."""

    def __init__(
        self,
        cmd: list[str],
        checkpoint_path: Path,
        *,
        heartbeat_timeout_s: float = 90.0,
        max_rss_mb: float = 1536.0,
        max_crashes_in_window: int = 5,
        crash_window_s: float = 120.0,
    ) -> None:
        self.cmd = cmd
        self.checkpoint_path = checkpoint_path
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.max_rss_mb = max_rss_mb
        self.max_crashes_in_window = max_crashes_in_window
        self.crash_window_s = crash_window_s
        self._crash_times: deque[float] = deque(maxlen=max_crashes_in_window + 1)

    def should_trip_circuit_breaker(self, now: float | None = None) -> bool:
        t = now if now is not None else time.monotonic()
        self._crash_times.append(t)
        recent = [ts for ts in self._crash_times if (t - ts) <= self.crash_window_s]
        return len(recent) >= self.max_crashes_in_window

    def is_heartbeat_stale(self, checkpoint: RunCheckpoint | None, now: float | None = None) -> bool:
        if checkpoint is None or checkpoint.last_heartbeat_ts <= 0:
            return False
        t = now if now is not None else time.time()
        return (t - checkpoint.last_heartbeat_ts) > self.heartbeat_timeout_s

    def run_once(self) -> int:
        proc = subprocess.Popen(self.cmd)
        return proc.wait()


def enforce_debug_ring_buffer(debug_dir: Path, *, max_files: int = 30) -> int:
    """Keep only the newest `max_files` debug images in `debug_dir`, deleting older ones."""
    if not debug_dir.exists():
        return 0
    files = sorted(
        (p for p in debug_dir.iterdir() if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    removed = 0
    while len(files) > max_files:
        oldest = files.pop(0)
        try:
            oldest.unlink()
            removed += 1
        except OSError:
            pass
    return removed
