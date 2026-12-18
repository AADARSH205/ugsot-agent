"""Post-action visual verification, NO_OP_ACTION detection, and loop breaking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

from agent.stability import compute_frame_pixels, compute_region_diff_ratio


@dataclass(frozen=True)
class VerificationResult:
    """Result of comparing before/after screenshots and target crops."""

    verified: bool
    failure_type: str  # "" | "NO_OP_ACTION" | "LOOP_DETECTED"
    full_diff_ratio: float
    target_diff_ratio: float
    reason: str


def compute_crop_diff_ratio(
    before_path: Path,
    after_path: Path,
    *,
    x: int,
    y: int,
    radius: int = 48,
    pixel_threshold: int = 12,
) -> float:
    """Compare a local region around (x, y) between two frames."""
    try:
        from PIL import Image

        with Image.open(before_path) as b_im, Image.open(after_path) as a_im:
            w, h = b_im.size
            if a_im.size != (w, h) or w <= 0 or h <= 0:
                return -1.0
            left = max(0, x - radius)
            top = max(0, y - radius)
            right = min(w, x + radius)
            bottom = min(h, y + radius)
            if right <= left or bottom <= top:
                return -1.0
            b_crop = b_im.crop((left, top, right, bottom)).convert("L")
            a_crop = a_im.crop((left, top, right, bottom)).convert("L")
            get_b = getattr(b_crop, "get_flattened_data", None) or b_crop.getdata
            get_a = getattr(a_crop, "get_flattened_data", None) or a_crop.getdata
            b_px = list(get_b())
            a_px = list(get_a())
        if not b_px or len(b_px) != len(a_px):
            return -1.0
        changed = sum(1 for p1, p2 in zip(b_px, a_px) if abs(p1 - p2) > pixel_threshold)
        return changed / len(b_px)
    except Exception:
        return -1.0


def verify_action_effect(
    before_path: Path | None,
    after_path: Path | None,
    *,
    action_type: str,
    x: int = 0,
    y: int = 0,
    min_full_diff: float = 0.002,
    min_target_diff: float = 0.01,
) -> VerificationResult:
    """Detect NO_OP_ACTION locally when neither full screen nor target crop changed."""
    if action_type in ("done", "ask_user"):
        return VerificationResult(
            verified=True,
            failure_type="",
            full_diff_ratio=1.0,
            target_diff_ratio=1.0,
            reason="No visual verification required",
        )
    unavailable = VerificationResult(
        False, "UNVERIFIED", 0.0, 0.0, "Missing, invalid or incompatible verification frames"
    )
    if before_path is None or after_path is None:
        return unavailable
    b_frame = compute_frame_pixels(before_path)
    a_frame = compute_frame_pixels(after_path)
    if b_frame is None or a_frame is None:
        return unavailable
    from PIL import Image

    try:
        with Image.open(before_path) as before, Image.open(after_path) as after:
            if before.size != after.size:
                return unavailable
            if action_type in ("click", "paste_code") and not (
                0 <= x < before.width and 0 <= y < before.height
            ):
                return unavailable
    except (ValueError, OSError):
        return unavailable

    full_diff, _ = compute_region_diff_ratio(b_frame, a_frame)
    target_diff = (
        compute_crop_diff_ratio(before_path, after_path, x=x, y=y)
        if action_type in ("click", "paste_code")
        else full_diff
    )

    if target_diff < 0:
        return unavailable
    if target_diff < min_target_diff and full_diff < min_full_diff:
        return VerificationResult(
            verified=False,
            failure_type="NO_OP_ACTION",
            full_diff_ratio=full_diff,
            target_diff_ratio=target_diff,
            reason=(
                f"NO_OP_ACTION: {action_type} at ({x}, {y}) caused no visual change "
                f"(full={full_diff:.4f}, target={target_diff:.4f})"
            ),
        )
    if action_type in ("click", "paste_code") and target_diff < min_target_diff:
        return VerificationResult(
            False, "UNVERIFIED", full_diff, target_diff, "Only unrelated screen regions changed"
        )
    return VerificationResult(
        verified=True,
        failure_type="",
        full_diff_ratio=full_diff,
        target_diff_ratio=target_diff,
        reason="Visual state updated",
    )


class LoopBreaker:
    """Tracks recent (screen_hash, action_type, rounded_xy) tuples to break stuck loops."""

    def __init__(self, maxlen: int = 3) -> None:
        self._recent: deque[tuple[str, str, tuple[int, int]]] = deque(maxlen=maxlen)

    def record(self, screen_hash: str, action_type: str, x: int, y: int) -> bool:
        """Record an action; return True if the exact same state+action persisted twice."""
        rounded = (x // 16, y // 16)
        entry = (screen_hash, action_type, rounded)
        repeated = entry in self._recent
        self._recent.append(entry)
        return repeated

    def clear(self) -> None:
        self._recent.clear()
