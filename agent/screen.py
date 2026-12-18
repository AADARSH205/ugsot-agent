"""macOS Screen, Window, Clipboard, and Native Input Controller."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.safety import EmergencyStopError, check_emergency_corner
from agent.stability import wait_until_screen_stable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UI_HELPER = PROJECT_ROOT / "bin" / "ui_helper"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "logs" / "runs"


@dataclass(frozen=True)
class WindowInfo:
    """Logical screen geometry and CGWindowID for a target application window."""

    window_id: int
    x: int
    y: int
    width: int
    height: int


class ScreenError(RuntimeError):
    """Base error for macOS screen/window automation failures."""


class AccessibilityPermissionError(ScreenError):
    """Raised when macOS Accessibility trust is missing for ui_helper."""


class ForegroundAppMismatchError(ScreenError):
    """Raised when the frontmost macOS app does not match the target app."""


def _escape_applescript_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _normalize_app_name(name: str) -> str:
    cleaned = name.strip().lower()
    if cleaned.endswith(".app"):
        cleaned = cleaned[:-4]
    return cleaned


class ScreenController:
    """Controls target macOS app focus, screenshots, clipboard, and ui_helper actions."""

    def __init__(
        self,
        app_name: str = "uGSOT Student",
        *,
        ui_helper_path: Path | None = None,
        runs_dir: Path | None = None,
        corner_threshold: float = 5.0,
        fast_capture: bool = True,
        jpeg_quality: int = 70,
        capture_max_dim: int = 896,
        strict_focus: bool = True,
        use_stdio: bool | None = None,
        subprocess_run=subprocess.run,
    ) -> None:
        self.app_name = app_name
        self.ui_helper_path = Path(ui_helper_path or DEFAULT_UI_HELPER)
        self.runs_dir = Path(runs_dir or DEFAULT_RUNS_DIR)
        self.corner_threshold = corner_threshold
        self.fast_capture = fast_capture
        self.jpeg_quality = jpeg_quality
        self.capture_max_dim = capture_max_dim
        self.strict_focus = strict_focus
        self._run = subprocess_run
        # Only use persistent stdio daemon for real subprocess execution unless explicitly requested.
        self.use_stdio = (subprocess_run is subprocess.run) if use_stdio is None else use_stdio
        self._current_run_dir: Path | None = None
        self._stdio_proc: subprocess.Popen[str] | None = None
        self._logical_max_dim: int | None = None
        self._logical_screen_size: tuple[int, int] | None = None
        self.last_capture_offset: tuple[int, int] = (0, 0)
        self.last_capture_logical_size: tuple[int, int] | None = None
        self._last_frame_dhash: int | None = None
        self.last_frame_changed: bool = True
        self._live_stream_wid: int | None = None
        self.last_layout_shift_ms: float = 0.0

    def __enter__(self) -> ScreenController:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Release modifiers and cleanly shut down persistent `ui_helper stdio` if active."""
        proc = self._stdio_proc
        if proc is None:
            return
        self._stdio_proc = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("stream-stop\nrelease-modifiers\nquit\n")
                proc.stdin.flush()
                proc.wait(timeout=1.0)
        except Exception:
            proc.kill()
        finally:
            self._live_stream_wid = None

    def release_modifiers(self) -> None:
        """Explicitly release any held Command/Shift/Option/Control keys."""
        if self._stdio_command("release-modifiers") is not None:
            return
        helper = self.ui_helper_path
        if helper.exists():
            self._run(
                [str(helper), "release-modifiers"], capture_output=True, text=True, check=False
            )

    def _ensure_ui_helper(self) -> Path:
        if not self.ui_helper_path.exists():
            raise ScreenError(
                f"ui_helper binary not found at {self.ui_helper_path}. Run ./setup.sh first."
            )
        return self.ui_helper_path

    def _stdio_command(self, line: str) -> str | None:
        """Send a single command to persistent `ui_helper stdio` if enabled; return payload or None."""
        if not self.use_stdio:
            return None
        helper = self._ensure_ui_helper()
        if not os.access(helper, os.X_OK):
            return None

        if self._stdio_proc is None or self._stdio_proc.poll() is not None:
            self._stdio_proc = subprocess.Popen(
                [str(helper), "stdio"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

        assert self._stdio_proc.stdin is not None
        assert self._stdio_proc.stdout is not None
        try:
            self._stdio_proc.stdin.write(f"{line}\n")
            self._stdio_proc.stdin.flush()
            reply = self._stdio_proc.stdout.readline().rstrip("\r\n")
        except Exception:
            self.close()
            return None

        if not reply:
            self.close()
            return None
        if reply.startswith("ERR\t"):
            raise ScreenError(reply[4:])
        if reply == "OK":
            return ""
        if reply.startswith("OK\t"):
            return reply[3:]
        return reply

    def verify_accessibility(self, *, prompt: bool = False) -> bool:
        """Run `ui_helper ax-check` and return True if Accessibility is trusted."""
        helper = self._ensure_ui_helper()
        cmd = [str(helper), "ax-check"]
        if prompt:
            cmd.append("--prompt")
        result = self._run(cmd, capture_output=True, text=True, check=False)
        return result.returncode == 0

    def verify_screen_recording(self) -> bool:
        """Run `ui_helper screen-check` and return True if Screen Recording is allowed."""
        helper = self._ensure_ui_helper()
        result = self._run(
            [str(helper), "screen-check"], capture_output=True, text=True, check=False
        )
        return result.returncode == 0

    def ensure_accessibility(self) -> None:
        """Raise AccessibilityPermissionError if macOS Accessibility trust is missing."""
        if not self.verify_accessibility():
            raise AccessibilityPermissionError(
                "macOS Accessibility permission is not granted. Enable your terminal/Python "
                "host under System Settings > Privacy & Security > Accessibility."
            )

    def get_logical_screen_size(self) -> tuple[int, int]:
        """Return logical main-screen (width, height) in CoreGraphics points."""
        if self._logical_screen_size is not None:
            return self._logical_screen_size
        stdio_resp = self._stdio_command("screen-size")
        if stdio_resp and "," in stdio_resp:
            try:
                w_str, h_str = stdio_resp.split(",", maxsplit=1)
                self._logical_screen_size = (int(w_str), int(h_str))
                self._logical_max_dim = max(self._logical_screen_size)
                return self._logical_screen_size
            except ValueError:
                pass
        self._logical_screen_size = (1280, 832)
        self._logical_max_dim = 1280
        return self._logical_screen_size

    def get_logical_max_dim(self) -> int:
        """Return logical main-screen max dimension so captured images match CGEvent coordinates."""
        if self._logical_max_dim is not None:
            return self._logical_max_dim
        w, h = self.get_logical_screen_size()
        return max(w, h)

    def get_window_info(self) -> WindowInfo | None:
        """Return CGWindowID and logical bounds for the target app's main window, if found."""
        raw: str | None = None
        if self.use_stdio:
            try:
                raw = self._stdio_command(f"window-info {self.app_name}")
            except ScreenError:
                raw = None
        else:
            helper = self.ui_helper_path
            if helper.exists():
                res = self._run(
                    [str(helper), "window-info", self.app_name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0:
                    raw = res.stdout.strip()

        if not raw:
            return None
        parts = raw.strip().split(",")
        if len(parts) != 5:
            return None
        try:
            return WindowInfo(
                window_id=int(parts[0]),
                x=int(parts[1]),
                y=int(parts[2]),
                width=int(parts[3]),
                height=int(parts[4]),
            )
        except ValueError:
            return None

    def _is_target_frontmost(self, target_name: str | None = None) -> bool:
        expected = target_name or self.app_name
        try:
            return _normalize_app_name(self.get_frontmost_app()) == _normalize_app_name(expected)
        except ScreenError:
            return False

    def activate_named_app(
        self,
        app_name: str,
        *,
        wait_seconds: float = 2.0,
        settle_seconds: float = 0.25,
    ) -> None:
        """Bring any named macOS application to the foreground and wait until active."""
        if self._is_target_frontmost(app_name):
            return

        used_stdio = False
        if self.use_stdio:
            try:
                self._stdio_command(f"activate {app_name}")
                used_stdio = True
            except ScreenError:
                used_stdio = False

        if not used_stdio:
            escaped = _escape_applescript_string(app_name)
            script = f'tell application "{escaped}" to activate'
            result = self._run(
                ["osascript", "-e", script], capture_output=True, text=True, check=False
            )
            if result.returncode != 0:
                raise ScreenError(
                    f"Failed to activate '{app_name}': {result.stderr.strip() or result.stdout.strip()}"
                )

        if wait_seconds <= 0:
            return

        deadline = time.monotonic() + wait_seconds
        osascript_retried = not used_stdio
        retry_at = time.monotonic() + 0.35
        while time.monotonic() < deadline:
            if self._is_target_frontmost(app_name):
                if settle_seconds > 0:
                    time.sleep(settle_seconds)
                return
            if not osascript_retried and time.monotonic() >= retry_at:
                osascript_retried = True
                escaped = _escape_applescript_string(app_name)
                self._run(
                    ["osascript", "-e", f'tell application "{escaped}" to activate'],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            time.sleep(0.03)

    def activate_app(self, wait_seconds: float = 2.0) -> None:
        """Bring the target macOS application to the foreground and wait until active."""
        self.activate_named_app(self.app_name, wait_seconds=wait_seconds, settle_seconds=0.6)

    def get_frontmost_app(self) -> str:
        """Return the name of the current frontmost process (fast AppKit stdio or osascript fallback)."""
        stdio_resp = self._stdio_command("frontmost")
        if stdio_resp is not None:
            return stdio_resp.strip()

        script = (
            'tell application "System Events" to get name of first application process '
            "whose frontmost is true"
        )
        result = self._run(["osascript", "-e", script], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise ScreenError(
                f"Unable to query frontmost process: {result.stderr.strip() or result.stdout.strip()}"
            )
        return result.stdout.strip()

    def verify_foreground_app(self) -> str:
        """Abort with ForegroundAppMismatchError unless the target app is frontmost."""
        actual = self.get_frontmost_app()
        if _normalize_app_name(actual) != _normalize_app_name(self.app_name):
            raise ForegroundAppMismatchError(
                f"Foreground app mismatch: expected '{self.app_name}', active '{actual}'. "
                "Aborting input action for safety."
            )
        return actual

    def get_mouse_position(self) -> tuple[float, float]:
        """Return current cursor (x, y) coordinates from ui_helper."""
        stdio_resp = self._stdio_command("mouse-pos")
        if stdio_resp is not None:
            raw = stdio_resp.strip()
        else:
            helper = self._ensure_ui_helper()
            result = self._run(
                [str(helper), "mouse-pos"], capture_output=True, text=True, check=False
            )
            if result.returncode != 0:
                raise ScreenError(f"Failed to read mouse position: {result.stderr.strip()}")
            raw = result.stdout.strip()

        try:
            x_str, y_str = raw.split(",", maxsplit=1)
            return float(x_str), float(y_str)
        except ValueError as exc:
            raise ScreenError(f"Unexpected mouse-pos output: {raw!r}") from exc

    def ensure_safe_to_act(self, *, strict_focus: bool | None = None) -> None:
        """Check emergency corner always, and enforce or restore target app focus."""
        enforce_strict = self.strict_focus if strict_focus is None else strict_focus

        stdio_resp = self._stdio_command("status")
        if stdio_resp is not None and "\t" in stdio_resp:
            actual_app, pos_raw = stdio_resp.split("\t", maxsplit=1)
            try:
                x_str, y_str = pos_raw.split(",", maxsplit=1)
                pos = (float(x_str), float(y_str))
            except ValueError as exc:
                raise ScreenError(f"Unexpected status mouse-pos output: {pos_raw!r}") from exc
            check_emergency_corner(pos, corner_threshold=self.corner_threshold)

            if _normalize_app_name(actual_app) != _normalize_app_name(self.app_name):
                if enforce_strict:
                    raise ForegroundAppMismatchError(
                        f"Foreground app mismatch: expected '{self.app_name}', active '{actual_app.strip()}'. "
                        "Aborting input action for safety."
                    )
                self.activate_named_app(self.app_name, wait_seconds=1.5, settle_seconds=0.12)
                if not self._is_target_frontmost():
                    raise ForegroundAppMismatchError(
                        f"Could not refocus '{self.app_name}' from '{actual_app.strip()}'."
                    )
            return

        pos = self.get_mouse_position()
        check_emergency_corner(pos, corner_threshold=self.corner_threshold)
        if enforce_strict:
            self.verify_foreground_app()
        elif not self._is_target_frontmost():
            self.activate_named_app(self.app_name, wait_seconds=1.5, settle_seconds=0.12)
            self.verify_foreground_app()

    def create_run_dir(self, run_id: str | None = None) -> Path:
        """Create and cache a timestamped directory for run screenshots."""
        if run_id is None:
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        self._current_run_dir = run_dir
        return run_dir

    def _run_screencapture(
        self,
        base_args: list[str],
        output_path: Path,
        *,
        resize_max_dim: int,
    ) -> bool:
        cmd = ["screencapture", *base_args]
        if output_path.suffix.lower() in (".jpg", ".jpeg"):
            cmd.extend(["-t", "jpg"])
        cmd.append(str(output_path))

        result = self._run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not output_path.exists():
            return False

        if resize_max_dim > 0:
            self._run(
                [
                    "sips",
                    "-Z",
                    str(resize_max_dim),
                    "-s",
                    "formatOptions",
                    str(self.jpeg_quality),
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        return True

    def capture_live_frame(self, win_info: WindowInfo, output_path: Path) -> bool:
        """Read the latest frame from the persistent ScreenCaptureKit `SCStream` (<5 ms)."""
        if not self.use_stdio or not self.fast_capture:
            return False
        if self._live_stream_wid != win_info.window_id:
            res = self._stdio_command(f"stream-start {win_info.window_id} {self.capture_max_dim}")
            if res is None:
                return False
            self._live_stream_wid = win_info.window_id
            time.sleep(0.14)
        q = max(0.3, min(1.0, self.jpeg_quality / 100.0))
        res = self._stdio_command(f"stream-frame {output_path} {q:.2f}")
        if res is None:
            time.sleep(0.12)
            res = self._stdio_command(f"stream-frame {output_path} {q:.2f}")
        return res is not None and output_path.exists()

    def capture_screenshot(
        self,
        output_path: Path | None = None,
        step_index: int = 0,
        *,
        window_only: bool = False,
    ) -> Path:
        """Capture screen or background target window (`screencapture -x`), scaling to logical size."""
        use_fast = self.fast_capture and (
            output_path is None or output_path.suffix.lower() in (".jpg", ".jpeg")
        )
        if output_path is None:
            run_dir = self._current_run_dir or self.create_run_dir()
            ext = "jpg" if use_fast else "png"
            output_path = run_dir / f"step_{step_index:03d}.{ext}"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        win_info = self.get_window_info() if window_only else None
        if win_info is not None:
            if use_fast and self.capture_live_frame(win_info, output_path):
                self.last_capture_offset = (win_info.x, win_info.y)
                self.last_capture_logical_size = (win_info.width, win_info.height)
                if step_index > 0:
                    self._update_frame_change(output_path)
                return output_path
            resize_dim = (
                min(max(win_info.width, win_info.height), self.capture_max_dim) if use_fast else 0
            )
            if self._run_screencapture(
                ["-x", "-o", "-l", str(win_info.window_id)],
                output_path,
                resize_max_dim=resize_dim,
            ):
                self.last_capture_offset = (win_info.x, win_info.y)
                self.last_capture_logical_size = (win_info.width, win_info.height)
                if step_index > 0:
                    self._update_frame_change(output_path)
                return output_path

        # Fallback: target window was minimized, hidden, or on another Space.
        prev_app = ""
        if window_only and not self.strict_focus:
            try:
                prev_app = self.get_frontmost_app()
            except ScreenError:
                prev_app = ""
            if _normalize_app_name(prev_app) != _normalize_app_name(self.app_name):
                self.activate_named_app(self.app_name, wait_seconds=1.5, settle_seconds=0.35)

        try:
            self.last_capture_offset = (0, 0)
            self.last_capture_logical_size = self.get_logical_screen_size()
            resize_dim = (
                min(max(self.last_capture_logical_size), self.capture_max_dim) if use_fast else 0
            )
            if not self._run_screencapture(["-x", "-C"], output_path, resize_max_dim=resize_dim):
                raise ScreenError(
                    "screencapture failed. Verify Screen Recording permission in System Settings."
                )
            if step_index > 0:
                self._update_frame_change(output_path)
            return output_path
        finally:
            if prev_app and _normalize_app_name(prev_app) != _normalize_app_name(self.app_name):
                try:
                    self.activate_named_app(prev_app, wait_seconds=1.0, settle_seconds=0.05)
                except ScreenError:
                    pass

    def _update_frame_change(self, image_path: Path, *, max_hamming: int = 3) -> bool:
        """Compute a tiny grayscale dHash so unchanged frames (ignoring clock ticks) are flagged."""
        try:
            from PIL import Image

            with Image.open(image_path) as im:
                gray = im.convert("L").resize((17, 16))
                get_px = getattr(gray, "get_flattened_data", None) or gray.getdata
                pixels = list(get_px())
            dhash = 0
            bit = 1
            for row in range(16):
                base = row * 17
                for col in range(16):
                    if pixels[base + col] < pixels[base + col + 1]:
                        dhash |= bit
                    bit <<= 1
        except Exception:
            self.last_frame_changed = True
            return True

        prev = self._last_frame_dhash
        self._last_frame_dhash = dhash
        if prev is None:
            self.last_frame_changed = True
            return True
        changed = (prev ^ dhash).bit_count() > max_hamming
        self.last_frame_changed = changed
        return changed

    def extract_ocr_labels(self, image_path: Path, *, max_items: int = 40) -> list[dict[str, Any]]:
        """Run native Apple Vision OCR via `ui_helper ocr` for normalized 0..1000 UI labels."""
        if not image_path.exists():
            return []
        raw_json = self._stdio_command(f"ocr {image_path}")
        if raw_json is None:
            helper = self.ui_helper_path
            if not helper.exists() or not os.access(helper, os.X_OK):
                return []
            res = self._run(
                [str(helper), "ocr", str(image_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                return []
            raw_json = res.stdout.strip()
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        cleaned: list[dict[str, Any]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text or len(text) > 72:
                continue
            cleaned.append(
                {
                    "text": text,
                    "x_norm": int(item.get("x_norm", 0)),
                    "y_norm": int(item.get("y_norm", 0)),
                }
            )
            if len(cleaned) >= max_items:
                break
        return cleaned

    def annotate_screenshot_grid(self, image_path: Path) -> Path:
        """Render faint pixel ruler labels onto a copy for accurate vision coordinates."""
        helper = self.ui_helper_path
        if not helper.exists() or not os.access(helper, os.X_OK):
            return image_path
        annotated = image_path.with_name(f"{image_path.stem}_grid.jpg")
        result = self._run(
            [str(helper), "annotate-grid", str(image_path), str(annotated)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and annotated.exists():
            return annotated
        return image_path

    def wait_for_stable_frame(
        self,
        *,
        max_wait_s: float = 1.6,
        poll_s: float = 0.12,
        initial_delay_s: float = 0.15,
        window_only: bool = True,
        sleep_fn=time.sleep,
        clock=time.monotonic,
    ) -> float:
        """Poll frames until 2 consecutive diffs are < 0.15% (full frame + top 20% header)."""
        probe_dir = self._current_run_dir or self.runs_dir
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_path = probe_dir / ".settle_probe.jpg"

        res = wait_until_screen_stable(
            lambda p: self.capture_screenshot(output_path=p, window_only=window_only),
            probe_path,
            min_wait_ms=int(initial_delay_s * 1000),
            stable_window_ms=240,
            max_wait_ms=int(max_wait_s * 1000),
            poll_ms=int(poll_s * 1000),
            sleep_fn=sleep_fn,
            clock=clock,
        )
        self.last_layout_shift_ms = res.layout_shift_ms
        return res.settle_ms / 1000.0

    def save_debug_replay(
        self,
        image_path: Path,
        *,
        x: int,
        y: int,
        label: str,
        step_index: int,
        sub_index: int = 0,
        max_images: int = 20,
    ) -> Path | None:
        """Render a crosshair replay image into `logs/replay/` capped at `max_images`."""
        helper = self.ui_helper_path
        if not helper.exists() or not os.access(helper, os.X_OK) or not image_path.exists():
            return None
        replay_dir = self.runs_dir.parent / "replay"
        replay_dir.mkdir(parents=True, exist_ok=True)
        out_path = replay_dir / f"replay_{step_index:03d}_{sub_index:02d}.jpg"
        result = self._run(
            [str(helper), "draw-crosshair", str(image_path), str(out_path), str(x), str(y), label],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0 or not out_path.exists():
            return None

        existing = sorted(replay_dir.glob("replay_*.jpg"), key=lambda p: p.stat().st_mtime)
        while len(existing) > max_images:
            oldest = existing.pop(0)
            oldest.unlink(missing_ok=True)
        return out_path

    def set_clipboard(self, text: str) -> None:
        """Write UTF-8 text to the macOS clipboard using `pbcopy`."""
        result = self._run(["pbcopy"], input=text.encode("utf-8"), capture_output=True, check=False)
        if result.returncode != 0:
            raise ScreenError(f"pbcopy failed with code {result.returncode}")

    def get_clipboard(self) -> str:
        """Read UTF-8 text from the macOS clipboard using `pbpaste`."""
        result = self._run(["pbpaste"], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise ScreenError(f"pbpaste failed: {result.stderr.strip()}")
        return result.stdout

    def get_clipboard_safe(self) -> str | None:
        """Read UTF-8 clipboard text safely, returning None on empty or non-UTF8 pasteboards."""
        try:
            result = self._run(["pbpaste"], capture_output=True, text=False, check=False)
        except Exception:
            return None
        if result.returncode != 0:
            return None
        raw = result.stdout
        if raw is None:
            return None
        if isinstance(raw, str):
            return raw
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return None

    def _exec_helper_unchecked(self, *args: str) -> None:
        stdio_cmd = " ".join(args)
        if self._stdio_command(stdio_cmd) is not None:
            return
        helper = self._ensure_ui_helper()
        result = self._run([str(helper), *args], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise ScreenError(
                f"ui_helper {stdio_cmd} failed (code={result.returncode}): {result.stderr.strip()}"
            )

    def _run_helper(self, *args: str) -> None:
        self.ensure_safe_to_act()
        self._exec_helper_unchecked(*args)

    def clamp_safe_coords(self, x: int, y: int) -> tuple[int, int]:
        """Clamp cursor coordinates away from macOS top menu bar (y < 20) and hot corners."""
        safe_y = max(20, y)
        if x <= self.corner_threshold and safe_y <= self.corner_threshold:
            safe_y = int(self.corner_threshold) + 20
        return (x, safe_y)

    def park_cursor(self) -> None:
        """Move cursor to a neutral safe margin (left edge, 50% height) to clear hover tooltips."""
        try:
            win_info = self.get_window_info()
            if win_info is not None:
                px = win_info.x + 12
                py = max(20, win_info.y + win_info.height // 2)
            else:
                sw, sh = self.get_logical_screen_size()
                px = max(12, min(20, sw - 20))
                py = max(24, sh // 2)
            self._exec_helper_unchecked("scroll", str(px), str(py), "0")
        except Exception:
            pass

    def click(self, x: int, y: int) -> None:
        """Click at logical screen coordinates (x, y) after foreground & OS-edge verification."""
        sx, sy = self.clamp_safe_coords(x, y)
        self._run_helper("click", str(sx), str(sy))
        self.park_cursor()

    def scroll(self, x: int, y: int, dy: int) -> None:
        """Scroll vertically by `dy` lines at (x, y) after foreground verification."""
        self._run_helper("scroll", str(x), str(y), str(dy))

    def paste(self) -> None:
        """Send Cmd+V after foreground verification."""
        self._run_helper("paste")

    def key(self, key_name: str) -> None:
        """Send a named key (`return|tab|esc|selectall|backspace`) after foreground verification."""
        self._run_helper("key", key_name)

    def paste_code(self, code: str, x: int | None = None, y: int | None = None) -> None:
        """Focus editor, snapshot clipboard, copy `code`, Cmd+A, Cmd+V, and restore clipboard."""
        self.ensure_safe_to_act()
        prev_clipboard = self.get_clipboard_safe()
        try:
            if x is not None and y is not None:
                self._exec_helper_unchecked("click", str(x), str(y))
                time.sleep(0.03)
            self.set_clipboard(code)
            self._exec_helper_unchecked("key", "selectall")
            time.sleep(0.02)
            self._exec_helper_unchecked("paste")
            time.sleep(0.04)
        finally:
            if prev_clipboard is not None:
                try:
                    self.set_clipboard(prev_clipboard)
                except ScreenError:
                    pass


__all__ = [
    "AccessibilityPermissionError",
    "EmergencyStopError",
    "ForegroundAppMismatchError",
    "ScreenController",
    "ScreenError",
    "WindowInfo",
]
