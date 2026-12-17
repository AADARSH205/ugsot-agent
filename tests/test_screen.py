"""Unit tests for ScreenController with mocked macOS commands."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.safety import EmergencyStopError
from agent.screen import (
    AccessibilityPermissionError,
    ForegroundAppMismatchError,
    ScreenController,
)


def _fake_result(
    returncode: int = 0, stdout: str | bytes = "", stderr: str = ""
) -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_verify_accessibility_reads_exit_code(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")

    ctrl_ok = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        subprocess_run=lambda cmd, **kw: _fake_result(0, "AXIsProcessTrusted=true\n"),
    )
    assert ctrl_ok.verify_accessibility() is True
    ctrl_ok.ensure_accessibility()

    ctrl_bad = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        subprocess_run=lambda cmd, **kw: _fake_result(1, "", "AXIsProcessTrusted=false\n"),
    )
    assert ctrl_bad.verify_accessibility() is False
    with pytest.raises(AccessibilityPermissionError):
        ctrl_bad.ensure_accessibility()


def test_click_aborts_when_foreground_app_mismatch(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[0] == "osascript":
            return _fake_result(0, "Safari\n")
        return _fake_result(0, "500.0,400.0\n")

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        subprocess_run=fake_run,
    )

    with pytest.raises(ForegroundAppMismatchError, match="Safari"):
        ctrl.click(700, 350)

    # Confirm ui_helper click was NEVER invoked
    assert not any("click" in c for c in calls)


def test_click_aborts_when_mouse_in_emergency_corner(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[0] == "osascript":
            return _fake_result(0, "uGSOT Student\n")
        if len(cmd) >= 2 and cmd[1] == "mouse-pos":
            return _fake_result(0, "1.0,2.0\n")
        return _fake_result(0)

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        subprocess_run=fake_run,
    )

    with pytest.raises(EmergencyStopError, match="top-left corner"):
        ctrl.click(700, 350)

    assert not any("click" in c for c in calls)


def test_paste_code_sequence_uses_pbcopy_selectall_and_paste(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    recorded: list[tuple[list[str], bytes | None]] = []

    def fake_run(cmd, **kwargs):
        recorded.append((list(cmd), kwargs.get("input")))
        if cmd[0] == "osascript":
            return _fake_result(0, "uGSOT Student\n")
        if len(cmd) >= 2 and cmd[1] == "mouse-pos":
            return _fake_result(0, "500.0,400.0\n")
        return _fake_result(0)

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        subprocess_run=fake_run,
    )
    ctrl.paste_code("print('hi')", x=700, y=350)

    cmds = [c for c, _ in recorded]
    assert any(c[-3:] == ["click", "700", "350"] for c in cmds)
    assert any(c == ["pbcopy"] and inp == b"print('hi')" for c, inp in recorded)
    assert any(c[-2:] == ["key", "selectall"] for c in cmds)
    assert any(c[-1:] == ["paste"] for c in cmds)


def test_capture_screenshot_invokes_screencapture_x_c(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        if cmd[0] == "screencapture":
            Path(cmd[-1]).write_bytes(b"PNGDATA")
        return _fake_result(0)

    ctrl = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        fast_capture=False,
        subprocess_run=fake_run,
    )
    out = ctrl.capture_screenshot(step_index=3)
    assert out.exists()
    assert out.name == "step_003.png"
    assert captured_cmds[0][:3] == ["screencapture", "-x", "-C"]


def test_fast_capture_uses_jpg_and_sips_logical_resize(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        if cmd[0] == "screencapture":
            Path(cmd[-1]).write_bytes(b"JPGDATA")
        return _fake_result(0)

    ctrl = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        fast_capture=True,
        subprocess_run=fake_run,
    )
    out = ctrl.capture_screenshot(step_index=1)
    assert out.exists()
    assert out.name == "step_001.jpg"
    assert captured_cmds[0][:5] == ["screencapture", "-x", "-C", "-t", "jpg"]
    assert captured_cmds[1][0] == "sips"
    assert "-Z" in captured_cmds[1]


def test_activate_app_polls_until_target_becomes_frontmost(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    front_seq = iter(["Terminal", "Terminal", "uGSOT Student"])
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[0] == "osascript" and "frontmost" in cmd[-1]:
            return _fake_result(0, f"{next(front_seq, 'uGSOT Student')}\n")
        return _fake_result(0)

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        use_stdio=False,
        subprocess_run=fake_run,
    )
    ctrl.activate_app(wait_seconds=1.0)
    assert any(
        'tell application "uGSOT Student" to activate' in c[-1]
        for c in calls
        if c[0] == "osascript"
    )


def test_window_only_capture_sets_offset_and_uses_l_flag(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "window-info":
            return _fake_result(0, "1031,0,29,1280,640\n")
        if cmd[0] == "screencapture":
            Path(cmd[-1]).write_bytes(b"JPGDATA")
        return _fake_result(0)

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        fast_capture=True,
        use_stdio=False,
        subprocess_run=fake_run,
    )
    out = ctrl.capture_screenshot(step_index=1, window_only=True)
    assert out.exists()
    assert ctrl.last_capture_offset == (0, 29)
    assert any(c[:5] == ["screencapture", "-x", "-o", "-l", "1031"] for c in captured_cmds)


def test_non_strict_focus_refocuses_instead_of_aborting(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    front_states = iter(["Safari", "Safari", "uGSOT Student", "uGSOT Student"])
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[0] == "osascript" and "frontmost" in cmd[-1]:
            return _fake_result(0, f"{next(front_states, 'uGSOT Student')}\n")
        if len(cmd) >= 2 and cmd[1] == "mouse-pos":
            return _fake_result(0, "400.0,400.0\n")
        return _fake_result(0)

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        strict_focus=False,
        use_stdio=False,
        subprocess_run=fake_run,
    )
    ctrl.ensure_safe_to_act()
    assert any(
        'tell application "uGSOT Student" to activate' in c[-1]
        for c in calls
        if c[0] == "osascript"
    )


def test_window_capture_falls_back_to_fullscreen_when_window_id_fails(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    front_states = iter(["Terminal", "Terminal", "uGSOT Student", "uGSOT Student", "Terminal"])
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "window-info":
            return _fake_result(0, "1031,0,29,1280,640\n")
        if cmd[0] == "osascript" and "frontmost" in cmd[-1]:
            return _fake_result(0, f"{next(front_states, 'Terminal')}\n")
        if cmd[0] == "screencapture" and "-l" in cmd:
            return _fake_result(1, "", "could not create image from window")
        if cmd[0] == "screencapture":
            Path(cmd[-1]).write_bytes(b"FALLBACKJPG")
        return _fake_result(0)

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        fast_capture=True,
        strict_focus=False,
        use_stdio=False,
        subprocess_run=fake_run,
    )
    out = ctrl.capture_screenshot(step_index=1, window_only=True)
    assert out.exists()
    assert out.read_bytes() == b"FALLBACKJPG"
    assert ctrl.last_capture_offset == (0, 0)
    assert any(c[:3] == ["screencapture", "-x", "-C"] for c in calls)


def test_annotate_screenshot_grid_falls_back_when_helper_missing(tmp_path: Path) -> None:
    src = tmp_path / "step_001.jpg"
    src.write_bytes(b"RAW")
    ctrl = ScreenController(
        ui_helper_path=tmp_path / "missing_helper",
        runs_dir=tmp_path / "runs",
        use_stdio=False,
    )
    assert ctrl.annotate_screenshot_grid(src) == src


def test_save_debug_replay_draws_crosshair_and_caps_at_20_images(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    helper.chmod(0o755)
    src = tmp_path / "step_001.jpg"
    src.write_bytes(b"JPG")
    runs_dir = tmp_path / "logs" / "runs"
    replay_dir = tmp_path / "logs" / "replay"
    replay_dir.mkdir(parents=True)
    for i in range(21):
        old = replay_dir / f"replay_000_{i:02d}.jpg"
        old.write_bytes(b"OLD")

    def fake_run(cmd, **kwargs):
        if len(cmd) >= 2 and cmd[1] == "draw-crosshair":
            Path(cmd[3]).write_bytes(b"REPLAY")
        return _fake_result(0)

    ctrl = ScreenController(
        ui_helper_path=helper,
        runs_dir=runs_dir,
        use_stdio=False,
        subprocess_run=fake_run,
    )
    out = ctrl.save_debug_replay(src, x=1091, y=131, label="Next", step_index=1)
    assert out is not None and out.exists()
    assert len(list(replay_dir.glob("replay_*.jpg"))) == 20


def test_paste_code_preserves_and_restores_previous_clipboard(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    pbcopy_writes: list[bytes | None] = []

    def fake_run(cmd, **kwargs):
        if cmd[0] == "osascript":
            return _fake_result(0, "uGSOT Student\n")
        if len(cmd) >= 2 and cmd[1] == "mouse-pos":
            return _fake_result(0, "500.0,400.0\n")
        if cmd == ["pbpaste"]:
            return _fake_result(0, b"user-original-clipboard")
        if cmd == ["pbcopy"]:
            pbcopy_writes.append(kwargs.get("input"))
            return _fake_result(0)
        return _fake_result(0)

    ctrl = ScreenController(
        app_name="uGSOT Student",
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        use_stdio=False,
        subprocess_run=fake_run,
    )
    ctrl.paste_code("new_code()", x=700, y=350)
    assert pbcopy_writes == [b"new_code()", b"user-original-clipboard"]


def test_get_clipboard_safe_handles_non_utf8_and_release_modifiers(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd == ["pbpaste"]:
            return _fake_result(0, b"\xff\xfe\xfd")
        return _fake_result(0)

    ctrl = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        use_stdio=False,
        subprocess_run=fake_run,
    )
    assert ctrl.get_clipboard_safe() is None
    ctrl.release_modifiers()
    assert any(c[-1] == "release-modifiers" for c in calls)


def test_wait_for_stable_frame_exits_early_once_settled(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    sizes = iter([1000, 2500, 2510, 2515])
    now = [0.0]
    sleeps: list[float] = []

    def fake_run(cmd, **kwargs):
        if cmd[0] == "screencapture":
            Path(cmd[-1]).write_bytes(b"X" * next(sizes, 2515))
        return _fake_result(0)

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    ctrl = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        fast_capture=False,
        use_stdio=False,
        subprocess_run=fake_run,
    )
    elapsed = ctrl.wait_for_stable_frame(
        max_wait_s=2.0,
        poll_s=0.18,
        initial_delay_s=0.25,
        window_only=False,
        sleep_fn=fake_sleep,
        clock=lambda: now[0],
    )
    assert elapsed < 1.0
    assert not (tmp_path / "runs" / ".settle_probe.jpg").exists()


def test_wait_for_stable_frame_respects_timeout_when_still_changing(tmp_path: Path) -> None:
    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    sizes = iter([1000, 2000, 3000, 4000, 5000, 6000])
    now = [0.0]

    def fake_run(cmd, **kwargs):
        if cmd[0] == "screencapture":
            Path(cmd[-1]).write_bytes(b"X" * next(sizes, 9000))
        return _fake_result(0)

    def fake_sleep(dt: float) -> None:
        now[0] += dt

    ctrl = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        fast_capture=False,
        use_stdio=False,
        subprocess_run=fake_run,
    )
    elapsed = ctrl.wait_for_stable_frame(
        max_wait_s=0.8,
        poll_s=0.2,
        initial_delay_s=0.2,
        window_only=False,
        sleep_fn=fake_sleep,
        clock=lambda: now[0],
    )
    assert elapsed >= 0.8


def test_extract_ocr_labels_and_dhash_frame_change(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw

    helper = tmp_path / "ui_helper"
    helper.write_text("#!/bin/sh\n")
    helper.chmod(0o755)
    img1 = tmp_path / "frame1.jpg"
    img2 = tmp_path / "frame2.jpg"
    im = Image.new("RGB", (320, 200), (20, 22, 26))
    ImageDraw.Draw(im).rectangle([20, 20, 120, 60], fill=(40, 160, 80))
    im.save(img1)

    # Substantial visual change on second frame
    im2 = Image.new("RGB", (320, 200), (235, 235, 240))
    ImageDraw.Draw(im2).rectangle([160, 90, 300, 180], fill=(20, 40, 200))
    im2.save(img2)

    def fake_run(cmd, **kwargs):
        if len(cmd) >= 2 and cmd[1] == "ocr":
            return _fake_result(
                0,
                b'[{"text":"Run","x_norm":788,"y_norm":237},{"text":"Submit","x_norm":849,"y_norm":235}]',
            )
        return _fake_result(0)

    ctrl = ScreenController(
        ui_helper_path=helper,
        runs_dir=tmp_path / "runs",
        use_stdio=False,
        subprocess_run=fake_run,
    )
    labels = ctrl.extract_ocr_labels(img1)
    assert labels == [
        {"text": "Run", "x_norm": 788, "y_norm": 237},
        {"text": "Submit", "x_norm": 849, "y_norm": 235},
    ]
    assert ctrl._update_frame_change(img1) is True
    assert ctrl._update_frame_change(img1) is False
    assert ctrl._update_frame_change(img2) is True
