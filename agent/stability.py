"""Layout-stability gate using full-frame and top-20% header pixel diffs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class StabilityResult:
    """Outcome of waiting for UI layout and header animations to settle."""

    settled: bool
    settle_ms: float
    layout_shift_ms: float
    frames_checked: int


def compute_frame_pixels(image_path: Path) -> tuple[list[int], int, int] | None:
    """Load a downscaled 64x40 grayscale pixel array for fast (<2ms) diffing."""
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            gray = im.convert("L").resize((64, 40))
            get_px = getattr(gray, "get_flattened_data", None) or gray.getdata
            return list(get_px()), 64, 40
    except Exception:
        return None


def compute_region_diff_ratio(
    prev: tuple[list[int], int, int],
    curr: tuple[list[int], int, int],
    *,
    pixel_threshold: int = 12,
) -> tuple[float, float]:
    """Return (full_frame_diff_ratio, top_20pct_header_diff_ratio) in [0.0, 1.0]."""
    p_px, w, h = prev
    c_px, cw, ch = curr
    if len(p_px) != len(c_px) or w != cw or h != ch or not p_px:
        return (1.0, 1.0)

    total = len(p_px)
    header_end = max(1, (h // 5) * w)
    full_changed = 0
    header_changed = 0

    for idx, (a, b) in enumerate(zip(p_px, c_px)):
        if abs(a - b) > pixel_threshold:
            full_changed += 1
            if idx < header_end:
                header_changed += 1

    return (full_changed / total, header_changed / header_end)


def wait_until_screen_stable(
    capture_fn: Callable[[Path], Any],
    probe_path: Path,
    *,
    min_wait_ms: int = 150,
    stable_window_ms: int = 300,
    max_wait_ms: int = 2500,
    poll_ms: int = 120,
    diff_threshold: float = 0.0015,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> StabilityResult:
    """Poll frames until 2 consecutive diffs are < 0.15% (full frame & top 20% header)."""
    if max_wait_ms <= 0:
        return StabilityResult(settled=True, settle_ms=0.0, layout_shift_ms=0.0, frames_checked=0)

    start = clock()
    if min_wait_ms > 0:
        sleep_fn(min(min_wait_ms, max_wait_ms) / 1000.0)

    required_hits = max(2, round(stable_window_ms / max(1, poll_ms)))
    prev_frame: tuple[list[int], int, int] | None = None
    stable_hits = 0
    frames_checked = 0
    first_shift_at: float | None = None
    last_shift_at: float | None = None

    try:
        while (clock() - start) * 1000.0 < max_wait_ms:
            try:
                capture_fn(probe_path)
            except Exception:
                break
            frames_checked += 1
            cur_frame = compute_frame_pixels(probe_path)
            now = clock()
            if cur_frame is None:
                cur_size = probe_path.stat().st_size if probe_path.exists() else 0
                if isinstance(prev_frame, int) and prev_frame > 0:
                    if abs(cur_size - prev_frame) / prev_frame < 0.015:
                        stable_hits += 1
                        if stable_hits >= required_hits:
                            return StabilityResult(
                                settled=True,
                                settle_ms=(now - start) * 1000.0,
                                layout_shift_ms=0.0,
                                frames_checked=frames_checked,
                            )
                    else:
                        stable_hits = 0
                prev_frame = cur_size  # type: ignore[assignment]
            else:
                if isinstance(prev_frame, tuple):
                    full_diff, header_diff = compute_region_diff_ratio(prev_frame, cur_frame)
                    if full_diff < diff_threshold and header_diff < diff_threshold:
                        stable_hits += 1
                        if stable_hits >= required_hits:
                            shift_ms = (
                                (last_shift_at - first_shift_at) * 1000.0
                                if first_shift_at is not None and last_shift_at is not None
                                else 0.0
                            )
                            return StabilityResult(
                                settled=True,
                                settle_ms=(now - start) * 1000.0,
                                layout_shift_ms=max(0.0, shift_ms),
                                frames_checked=frames_checked,
                            )
                    else:
                        stable_hits = 0
                        if first_shift_at is None:
                            first_shift_at = now
                        last_shift_at = now
                prev_frame = cur_frame

            remaining_ms = max_wait_ms - (clock() - start) * 1000.0
            if remaining_ms <= 0:
                break
            sleep_fn(min(poll_ms, remaining_ms) / 1000.0)
    finally:
        probe_path.unlink(missing_ok=True)

    shift_ms = (
        (last_shift_at - first_shift_at) * 1000.0
        if first_shift_at is not None and last_shift_at is not None
        else 0.0
    )
    return StabilityResult(
        settled=False,
        settle_ms=(clock() - start) * 1000.0,
        layout_shift_ms=max(0.0, shift_ms),
        frames_checked=frames_checked,
    )
