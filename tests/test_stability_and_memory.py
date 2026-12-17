"""Tests for layout-stability gate, NO_OP_ACTION verifier, and dual-layer memory."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from agent.memory_store import DualLayerMemoryStore
from agent.stability import wait_until_screen_stable
from agent.verifier import LoopBreaker, verify_action_effect


def _make_frame(path: Path, *, banner_offset: int = 0) -> None:
    im = Image.new("RGB", (320, 200), (24, 26, 32))
    draw = ImageDraw.Draw(im)
    if banner_offset > 0:
        draw.rectangle([0, 0, 320, banner_offset], fill=(200, 140, 40))
    draw.rectangle([40, 60 + banner_offset, 280, 100 + banner_offset], fill=(40, 120, 220))
    im.save(path)


def test_wait_until_screen_stable_handles_1s_vertical_layout_shift(tmp_path: Path) -> None:
    now = [0.0]
    # Simulate 1.0s transient header shift ("Saving..." banner expanding/collapsing), then settled
    offsets = iter([0, 28, 14, 28, 14, 28, 14, 0, 0, 0, 0])

    def fake_capture(out: Path) -> None:
        _make_frame(out, banner_offset=next(offsets, 0))

    def fake_sleep(dt: float) -> None:
        now[0] += dt

    res = wait_until_screen_stable(
        fake_capture,
        tmp_path / ".probe.jpg",
        min_wait_ms=100,
        stable_window_ms=240,
        max_wait_ms=2500,
        poll_ms=120,
        sleep_fn=fake_sleep,
        clock=lambda: now[0],
    )
    assert res.settled is True
    assert res.layout_shift_ms >= 700.0
    assert not (tmp_path / ".probe.jpg").exists()


def test_noop_detection_creates_memory_and_tunes_next_step(tmp_path: Path) -> None:
    before = tmp_path / "before.jpg"
    after_same = tmp_path / "after_same.jpg"
    after_moved = tmp_path / "after_moved.jpg"
    _make_frame(before, banner_offset=0)
    _make_frame(after_same, banner_offset=0)
    _make_frame(after_moved, banner_offset=28)

    store = DualLayerMemoryStore(tmp_path / "ui_memory.json")
    v_noop = verify_action_effect(before, after_same, action_type="click", x=160, y=80)
    assert v_noop.verified is False
    assert v_noop.failure_type == "NO_OP_ACTION"

    store.record_layout_shift("python", 1050.0)
    rule = store.record_failure_episode(
        app_scope="python",
        failure_type=v_noop.failure_type,
        trigger="click Submit",
        mistake_to_avoid="Clicking (160,80) mid-shift",
        correct_behavior="Wait for settle before clicking Submit",
    )

    # Reload from disk and verify Layer A + Layer B persistence
    reloaded = DualLayerMemoryStore(tmp_path / "ui_memory.json")
    profile = reloaded.get_profile("python")
    assert profile.layout_shift_detected is True
    assert profile.post_click_settle_ms >= 1350

    block, ids = reloaded.format_rules_block("python")
    assert "## Learned Site Rules" in block
    assert rule.id in ids

    v_ok = verify_action_effect(before, after_moved, action_type="click", x=160, y=80)
    assert v_ok.verified is True
    reloaded.reinforce_rules(ids, succeeded=True)
    assert reloaded.rules[rule.id].times_prevented == 1

    lb = LoopBreaker()
    assert lb.record("h1", "click", 100, 200) is False
    assert lb.record("h1", "click", 102, 198) is True
