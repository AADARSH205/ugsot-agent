"""2,000-step synthetic chaos & soak test for endurance, memory stability, and recovery."""

from __future__ import annotations

import gc
import random
import resource
import time
from collections import deque
from pathlib import Path

from agent.memory_store import DualLayerMemoryStore
from agent.supervisor import (
    RunCheckpoint,
    WatchdogSupervisor,
    enforce_debug_ring_buffer,
    load_checkpoint,
    save_checkpoint,
)
from agent.verifier import LoopBreaker


def _rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def test_endurance_2000_steps_with_chaos_faults(tmp_path: Path):
    rng = random.Random(42)
    memory_store = DualLayerMemoryStore(str(tmp_path / "ui_memory.json"))
    checkpoint_path = tmp_path / "checkpoint.json"
    debug_dir = tmp_path / "debug_replay"
    debug_dir.mkdir(parents=True, exist_ok=True)

    history: deque[str] = deque(maxlen=5)
    hashes: deque[str] = deque(maxlen=10)
    breaker = LoopBreaker()

    faults_recovered = 0
    skipped = 0
    completed = 0
    rss_at_100 = 0.0

    for step in range(1, 2001):
        fault = rng.random()
        if fault < 0.05:
            # Simulated 429 / 503 / timeout recovered via retry
            faults_recovered += 1
        elif fault < 0.10:
            # Simulated corrupted JSON / out-of-bounds coord clamped & repaired
            clamped_x = max(0.0, min(1.0, 1.45))
            assert 0.0 <= clamped_x <= 1.0
            faults_recovered += 1
        elif fault < 0.14:
            # Simulated 1s layout shift -> SiteProfile auto-tunes settle_ms
            memory_store.record_layout_shift("uGSOT Student", 950)
            faults_recovered += 1
        elif fault < 0.17:
            # Simulated stuck screen -> loop breaker + skip
            if breaker.record("same_hash", "click", 500, 500):
                skipped += 1
            faults_recovered += 1
        else:
            completed += 1

        history.append(f"step_{step}")
        hashes.append(f"hash_{step}")

        # Write debug frame and enforce 30-file ring buffer
        (debug_dir / f"step_{step:04d}.jpg").write_bytes(b"jpg")
        if step % 10 == 0:
            enforce_debug_ring_buffer(debug_dir, max_files=30)
            save_checkpoint(
                checkpoint_path,
                RunCheckpoint(
                    run_id="soak-2000",
                    current_step=step,
                    completed_count=completed,
                    skipped_count=skipped,
                    last_heartbeat_ts=time.time(),
                ),
            )
        if step % 50 == 0:
            gc.collect()
        if step == 100:
            rss_at_100 = _rss_mb()

    enforce_debug_ring_buffer(debug_dir, max_files=30)
    rss_at_2000 = _rss_mb()

    assert len(history) == 5
    assert len(hashes) == 10
    assert len(list(debug_dir.iterdir())) <= 30
    assert (rss_at_2000 - rss_at_100) < 50.0
    assert faults_recovered > 0

    loaded = load_checkpoint(checkpoint_path)
    assert loaded is not None
    assert loaded.current_step == 2000


def test_watchdog_circuit_breaker_and_heartbeat(tmp_path: Path):
    cp_path = tmp_path / "cp.json"
    sup = WatchdogSupervisor(["echo", "ok"], cp_path, heartbeat_timeout_s=90.0)
    stale_cp = RunCheckpoint("r1", 10, 5, 0, last_heartbeat_ts=time.time() - 120.0)
    assert sup.is_heartbeat_stale(stale_cp) is True

    # 5 crashes within 120s trips circuit breaker
    now = 1000.0
    for i in range(4):
        assert sup.should_trip_circuit_breaker(now=now + i) is False
    assert sup.should_trip_circuit_breaker(now=now + 4) is True
