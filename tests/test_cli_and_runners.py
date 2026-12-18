"""Unit tests for CLI --help, DesktopAgentRunner, and WebAgentRunner."""

from pathlib import Path

import pytest

from agent import cli, web_runner
from agent import runner as desktop_runner
from agent.safety import AgentAction
from agent.screen import ForegroundAppMismatchError


@pytest.mark.parametrize(
    "entrypoint",
    [cli.main, desktop_runner.main, web_runner.main],
)
def test_cli_help_exits_cleanly(entrypoint) -> None:
    with pytest.raises(SystemExit) as exc:
        entrypoint(["--help"])
    assert exc.value.code == 0


def test_cli_subcommands_help_exit_cleanly() -> None:
    for sub in ("check", "desktop", "web"):
        with pytest.raises(SystemExit) as exc:
            cli.main([sub, "--help"])
        assert exc.value.code == 0


def test_cli_check_passes_prompt_and_reports_status(monkeypatch, capsys) -> None:
    calls: list[bool] = []

    class FakeCtrl:
        def __init__(self, app_name: str = "uGSOT Student") -> None:
            self.ui_helper_path = Path("/tmp/ui_helper")

        def verify_accessibility(self, *, prompt: bool = False) -> bool:
            calls.append(prompt)
            return False

        def verify_screen_recording(self) -> bool:
            return True

    monkeypatch.setattr(cli, "ScreenController", FakeCtrl)
    rc = cli.main(["check", "--prompt"])
    out = capsys.readouterr()
    assert rc == 1
    assert calls == [True]
    assert "Accessibility trusted: False" in out.out
    assert "Screen Recording trusted: True" in out.out
    assert "--prompt" in out.err


class FakeScreen:
    corner_threshold = 5.0

    def __init__(self, tmp_path: Path, fail_fg_on_step: int | None = None) -> None:
        self.tmp_path = tmp_path
        self.fail_fg_on_step = fail_fg_on_step
        self.check_count = 0
        self.actions: list[tuple] = []

    def ensure_accessibility(self) -> None:
        pass

    def activate_app(self, wait_seconds: float = 0.6) -> None:
        pass

    def create_run_dir(self) -> Path:
        d = self.tmp_path / "run"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_mouse_position(self) -> tuple[float, float]:
        return (500.0, 500.0)

    def verify_foreground_app(self) -> str:
        self.check_count += 1
        if self.fail_fg_on_step is not None and self.check_count >= self.fail_fg_on_step:
            raise ForegroundAppMismatchError("Switched to Notes")
        return "uGSOT Student"

    def capture_screenshot(self, step_index: int = 0) -> Path:
        p = self.tmp_path / f"step_{step_index:03d}.png"
        p.write_bytes(b"fake-png")
        return p

    def click(self, x: int, y: int) -> None:
        self.actions.append(("click", x, y))

    def scroll(self, x: int, y: int, dy: int) -> None:
        self.actions.append(("scroll", x, y, dy))

    def paste_code(self, code: str, x: int | None = None, y: int | None = None) -> None:
        self.actions.append(("paste_code", code, x, y))

    def key(self, key_name: str) -> None:
        self.actions.append(("key", key_name))


class SequenceVisionPlanner:
    def __init__(self, actions: list[AgentAction]) -> None:
        self._actions = list(actions)

    def next_action(self, **kwargs) -> AgentAction:
        return self._actions.pop(0)


def test_desktop_runner_executes_mcq_and_code_then_pauses_before_finish(tmp_path: Path) -> None:
    screen = FakeScreen(tmp_path)
    planner = SequenceVisionPlanner(
        [
            AgentAction(
                thought="Select MCQ radio", action="click", x=1190, y=410, status="Selected B"
            ),
            AgentAction(
                thought="Verified highlight, paste code",
                action="paste_code",
                x=700,
                y=350,
                code="print(42)",
                status="Pasted solution",
            ),
            AgentAction(
                thought="Click Finish assessment",
                action="click",
                x=1175,
                y=162,
                status="Finish assessment",
            ),
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Complete quiz",
        auto_submit=False,
        step_delay=0.0,
    )
    prompts: list[str] = []

    def deny_confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        confirm_fn=deny_confirm,
        sleep_fn=lambda _: None,
    )
    result = runner.run()

    assert result.status == "awaiting_confirmation"
    assert len(prompts) == 1
    assert "Selected B" in prompts[0]
    assert screen.actions == [
        ("click", 1190, 410),
        ("paste_code", "print(42)", 700, 350),
    ]


def test_desktop_runner_emergency_stops_on_foreground_change(tmp_path: Path) -> None:
    screen = FakeScreen(tmp_path, fail_fg_on_step=2)
    planner = SequenceVisionPlanner(
        [
            AgentAction(thought="Step 1", action="click", x=1190, y=410, status="Step 1"),
            AgentAction(thought="Step 2", action="click", x=1090, y=162, status="Next"),
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(goal="Complete quiz", step_delay=0.0)
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        sleep_fn=lambda _: None,
    )
    result = runner.run()
    assert result.status == "emergency_stop"
    assert "Notes" in result.stop_reason


class FakePage:
    def __init__(self, dom_states: list[dict]) -> None:
        self.dom_states = list(dom_states)
        self.turbo_loaded = False
        self.executed: list[tuple[str, object]] = []

    def evaluate(self, script: str, arg=None):
        if "Boolean(window.PortalTurbo)" in script:
            return self.turbo_loaded
        if "window.PortalTurbo =" in script:
            self.turbo_loaded = True
            return None
        if "extractPageState" in script:
            return self.dom_states.pop(0)
        if "selectOptionByText" in script:
            self.executed.append(("selectOptionByText", arg))
            return True
        if "injectCode" in script:
            self.executed.append(("injectCode", arg))
            return {"ok": True, "matched": "monaco", "detail": "ok", "error": ""}
        if "clickButtonByText" in script:
            self.executed.append(("clickButtonByText", arg))
            return {"ok": True, "matched": str(arg), "detail": "ok", "error": ""}
        return None


class SequenceWebPlanner:
    def __init__(self, actions: list[web_runner.WebAction]) -> None:
        self._actions = list(actions)

    def next_action(self, **kwargs) -> web_runner.WebAction:
        return self._actions.pop(0)


def test_web_runner_injects_code_and_blocks_finish_without_confirmation() -> None:
    page = FakePage(
        [
            {
                "hasPasswordInput": False,
                "bodyText": "Q1",
                "radios": [],
                "buttons": ["Run", "Submit"],
            },
            {
                "hasPasswordInput": False,
                "bodyText": "Passed",
                "radios": [],
                "buttons": ["Finish assessment"],
            },
        ]
    )
    planner = SequenceWebPlanner(
        [
            web_runner.WebAction(
                thought="Inject code", action="inject_code", code="x = 1", status="Code injected"
            ),
            web_runner.WebAction(
                thought="Finish", action="click_button", target="Finish assessment", status="Finish"
            ),
        ]
    )
    cfg = web_runner.WebRunnerConfig(goal="Solve Q1", step_delay=0.0, auto_submit=False)
    runner = web_runner.WebAgentRunner(
        cfg,
        planner=planner,
        confirm_fn=lambda _: False,
        sleep_fn=lambda _: None,
    )
    result = runner.run_on_page(page)

    assert result.status == "awaiting_confirmation"
    assert page.executed == [("injectCode", "x = 1")]


def test_web_runner_pauses_on_password_login_page() -> None:
    page = FakePage(
        [{"hasPasswordInput": True, "bodyText": "Sign in", "radios": [], "buttons": ["Login"]}]
    )
    planner = SequenceWebPlanner([])
    cfg = web_runner.WebRunnerConfig(goal="Solve Q1", step_delay=0.0)
    runner = web_runner.WebAgentRunner(cfg, planner=planner, sleep_fn=lambda _: None)
    result = runner.run_on_page(page)

    assert result.status == "paused_auth"
    assert "sign in" in result.stop_reason.lower()


class BatchVisionPlanner:
    def __init__(self, batches: list[list[AgentAction]]) -> None:
        self._batches = list(batches)

    def next_actions(self, **kwargs) -> list[AgentAction]:
        return self._batches.pop(0)


def test_desktop_runner_executes_batch_with_custom_wait_ms_and_stops_at_finish(
    tmp_path: Path,
) -> None:
    screen = FakeScreen(tmp_path)
    sleeps: list[float] = []
    planner = BatchVisionPlanner(
        [
            [
                AgentAction(
                    thought="Paste", action="paste_code", x=700, y=350, code="x=1", wait_ms=120
                ),
                AgentAction(thought="Run", action="click", x=1010, y=220, wait_ms=1400),
            ],
            [
                AgentAction(thought="Submit Q", action="click", x=1085, y=220, wait_ms=200),
                AgentAction(
                    thought="Finish", action="click", x=1175, y=162, status="Finish assessment"
                ),
            ],
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(goal="Fast batch", step_delay=0.25, auto_submit=False)
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        confirm_fn=lambda _: False,
        sleep_fn=sleeps.append,
    )
    result = runner.run()

    assert result.status == "awaiting_confirmation"
    assert screen.actions == [
        ("paste_code", "x=1", 700, 350),
        ("click", 1010, 220),
        ("click", 1085, 220),
    ]
    assert sleeps == [0.12, 1.4, 0.2]


def test_desktop_runner_retries_once_on_action_parse_error(tmp_path: Path) -> None:
    from agent.safety import ActionParseError

    screen = FakeScreen(tmp_path)

    class FlakyPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def next_actions(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise ActionParseError("Invalid key 'ugsot student'")
            return [AgentAction(thought="Recovered", action="done", status="OK")]

    cfg = desktop_runner.DesktopRunnerConfig(goal="Recover", step_delay=0.0)
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=FlakyPlanner(),
        sleep_fn=lambda _: None,
    )
    result = runner.run()
    assert result.status == "done"
    assert result.stop_reason == "OK"


def test_desktop_runner_background_mode_translates_offset_and_restores_focus(
    tmp_path: Path,
) -> None:
    class BgScreen(FakeScreen):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.last_capture_offset = (0, 29)
            self.activated_apps: list[str] = []
            self.window_only_flags: list[bool] = []

        def get_window_info(self):
            return object()

        def get_frontmost_app(self) -> str:
            return "Safari"

        def activate_named_app(self, app_name: str, **kwargs) -> None:
            self.activated_apps.append(app_name)

        def capture_screenshot(self, step_index: int = 0, *, window_only: bool = False) -> Path:
            self.window_only_flags.append(window_only)
            return super().capture_screenshot(step_index=step_index)

    screen = BgScreen(tmp_path)
    planner = BatchVisionPlanner(
        [
            [
                AgentAction(thought="Click Submit", action="click", x=1085, y=191),
                AgentAction(thought="Done", action="done", status="Completed"),
            ]
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Bg test",
        step_delay=0.0,
        strict_focus=False,
        restore_focus=True,
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        sleep_fn=lambda _: None,
    )
    result = runner.run()

    assert result.status == "done"
    assert screen.window_only_flags == [True]
    # Window-local y=191 + offset 29 -> 220
    assert screen.actions == [("click", 1085, 220)]
    assert screen.activated_apps == ["Safari"]


def test_desktop_runner_translates_negative_multimonitor_coordinates(tmp_path: Path) -> None:
    class LeftMonitorScreen(FakeScreen):
        last_capture_offset = (-1280, -100)

        def capture_screenshot(self, step_index: int = 0, *, window_only: bool = False) -> Path:
            return super().capture_screenshot(step_index=step_index)

    screen = LeftMonitorScreen(tmp_path)
    planner = BatchVisionPlanner(
        [
            [
                AgentAction(thought="Click left monitor", action="click", x=200, y=300),
                AgentAction(thought="Done", action="done", status="OK"),
            ]
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Left monitor", step_delay=0.0, strict_focus=False
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        sleep_fn=lambda _: None,
    )
    res = runner.run()
    assert res.status == "done"
    assert screen.actions == [("click", -1080, 200)]


def test_desktop_runner_scales_2x_retina_lossless_png_to_logical_points(tmp_path: Path) -> None:
    import struct

    class RetinaScreen(FakeScreen):
        last_capture_offset = (0, 29)
        last_capture_logical_size = (1280, 803)

        def capture_screenshot(self, step_index: int = 0, *, window_only: bool = False) -> Path:
            p = self.tmp_path / f"step_{step_index:03d}.png"
            ihdr = struct.pack(">IIBBBBB", 2560, 1606, 8, 2, 0, 0, 0)
            p.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr)
            return p

    screen = RetinaScreen(tmp_path)
    # Planner returns 2x PNG pixel coordinates (2182, 262) -> logical (1091, 131) + offset (0, 29) -> (1091, 160)
    planner = BatchVisionPlanner(
        [
            [
                AgentAction(thought="Click Next", action="click", x=2182, y=262),
                AgentAction(thought="Done", action="done", status="OK"),
            ]
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Retina lossless",
        step_delay=0.0,
        fast_capture=False,
        strict_focus=False,
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        sleep_fn=lambda _: None,
    )
    res = runner.run()
    assert res.status == "done"
    assert screen.actions == [("click", 1091, 160)]


def test_desktop_runner_emits_stall_alert_and_stops_on_repeated_dead_clicks(
    tmp_path: Path,
) -> None:
    screen = FakeScreen(tmp_path)
    seen_histories: list[list[dict]] = []

    class StuckPlanner:
        def next_actions(self, *, history, **kwargs):
            seen_histories.append(list(history))
            return [AgentAction(thought="Click Next", action="click", x=1090, y=162, status="Next")]

    cfg = desktop_runner.DesktopRunnerConfig(goal="Advance", step_delay=0.0, max_steps=10)
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=StuckPlanner(),
        sleep_fn=lambda _: None,
    )
    result = runner.run()

    assert result.status == "ask_user"
    assert "3 identical clicks" in result.stop_reason
    assert any(item.get("action") == "stall_alert" for item in seen_histories[2])


def test_desktop_runner_step_mode_can_skip_or_quit(tmp_path: Path) -> None:
    screen = FakeScreen(tmp_path)
    planner = SequenceVisionPlanner(
        [
            AgentAction(thought="Skip me", action="click", x=100, y=200, status="Click 1"),
            AgentAction(thought="Stop me", action="click", x=300, y=400, status="Click 2"),
        ]
    )
    prompts: list[str] = []
    choices = iter(["s", "q"])

    def fake_step_prompt(msg: str) -> str:
        prompts.append(msg)
        return next(choices)

    cfg = desktop_runner.DesktopRunnerConfig(goal="Step test", step_delay=0.0, step_mode=True)
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        step_prompt_fn=fake_step_prompt,
        sleep_fn=lambda _: None,
    )
    result = runner.run()
    assert result.status == "ask_user"
    assert "Stopped by user" in result.stop_reason
    assert screen.actions == []
    assert len(prompts) == 2


def test_read_image_size_parses_png_and_jpeg(tmp_path: Path) -> None:
    import struct

    png_path = tmp_path / "sample.png"
    ihdr = struct.pack(">IIBBBBB", 1280, 640, 8, 2, 0, 0, 0)
    png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr)
    assert desktop_runner._read_image_size(png_path) == (1280, 640)

    jpg_path = tmp_path / "sample.jpg"
    sof0 = b"\xff\xc0" + struct.pack(">HBHH", 11, 8, 640, 1280) + b"\x03\x01\x11\x00"
    jpg_path.write_bytes(b"\xff\xd8" + sof0 + b"\xff\xd9")
    assert desktop_runner._read_image_size(jpg_path) == (1280, 640)


class BatchWebPlanner:
    def __init__(self, batches: list[list[web_runner.WebAction]]) -> None:
        self._batches = list(batches)

    def next_actions(self, **kwargs) -> list[web_runner.WebAction]:
        return self._batches.pop(0)


def test_web_runner_executes_batch_in_single_planner_round_trip() -> None:
    page = FakePage(
        [
            {
                "hasPasswordInput": False,
                "bodyText": "Q1",
                "radios": [],
                "buttons": ["Run", "Submit"],
            },
        ]
    )
    sleeps: list[float] = []
    planner = BatchWebPlanner(
        [
            [
                web_runner.WebAction(
                    thought="Code", action="inject_code", code="print(1)", wait_ms=100
                ),
                web_runner.WebAction(
                    thought="Run", action="click_button", target="Run", wait_ms=800
                ),
                web_runner.WebAction(thought="Done", action="done", status="All done"),
            ]
        ]
    )
    cfg = web_runner.WebRunnerConfig(goal="Fast web batch", step_delay=0.15)
    runner = web_runner.WebAgentRunner(cfg, planner=planner, sleep_fn=sleeps.append)
    result = runner.run_on_page(page)

    assert result.status == "done"
    assert page.executed == [("injectCode", "print(1)"), ("clickButtonByText", "Run")]
    assert sleeps == [0.1, 0.8]


def test_coding_prompts_enforce_run_then_submit_then_next_workflow() -> None:
    for prompt in (
        desktop_runner.SYSTEM_INSTRUCTIONS,
        desktop_runner.NVIDIA_SYSTEM_INSTRUCTIONS,
    ):
        assert "Submit coding solution" in prompt
        assert "NEVER skip straight" in prompt
        assert "Solved" in prompt
        assert "Submitting..." in prompt
        assert "Finish assessment" in prompt

    assert "Submit coding solution" in web_runner.WEB_SYSTEM_INSTRUCTIONS
    assert "do NOT skip straight to Next" in web_runner.WEB_SYSTEM_INSTRUCTIONS
    assert "Submitting..." in web_runner.WEB_SYSTEM_INSTRUCTIONS
    assert "Solved" in web_runner.WEB_SYSTEM_INSTRUCTIONS


def test_desktop_runner_catches_repeated_coding_submit_loop_across_wait_steps(
    tmp_path: Path,
) -> None:
    screen = FakeScreen(tmp_path)
    seen_histories: list[list[dict[str, object]]] = []

    class SubmitLoopPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def next_actions(self, *, history, **kwargs):
            self.calls += 1
            seen_histories.append([dict(item) for item in history])
            if self.calls == 2:
                return [
                    AgentAction(
                        thought="Spinner shown",
                        action="scroll",
                        x=640,
                        y=402,
                        dy=0,
                        wait_ms=1200,
                        status="Waiting for test results",
                    )
                ]
            return [
                AgentAction(
                    thought="Click coding Submit again",
                    action="click",
                    x=1087,
                    y=189,
                    wait_ms=1200,
                    status="Submit coding solution",
                )
            ]

    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Complete pending coding questions",
        step_delay=0.0,
        max_steps=10,
        non_interactive=True,
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=SubmitLoopPlanner(),
        sleep_fn=lambda _: None,
    )
    result = runner.run()

    assert result.status == "ask_user"
    assert "4 coding Submit clicks" in result.stop_reason
    assert any(
        item.get("action") == "stall_alert" and "ALREADY SUBMITTED" in str(item.get("status", ""))
        for item in seen_histories[3]
    )


def test_desktop_runner_executes_coding_run_submit_then_next_without_tripping_safety(
    tmp_path: Path,
) -> None:
    screen = FakeScreen(tmp_path)
    sleeps: list[float] = []
    planner = BatchVisionPlanner(
        [
            [
                AgentAction(
                    thought="Paste Python solution",
                    action="paste_code",
                    x=832,
                    y=321,
                    code="print(sum(map(int, input().split())))",
                    wait_ms=200,
                    status="Paste solution",
                ),
                AgentAction(
                    thought="Click Run to verify sample cases",
                    action="click",
                    x=1008,
                    y=190,
                    wait_ms=1600,
                    status="Click Run",
                ),
            ],
            [
                AgentAction(
                    thought="2/2 tests passed; click green Submit before Next",
                    action="click",
                    x=1087,
                    y=189,
                    wait_ms=1200,
                    status="Submit coding solution",
                ),
            ],
            [
                AgentAction(
                    thought="Coding question submitted; advance to next question",
                    action="click",
                    x=1091,
                    y=131,
                    wait_ms=1500,
                    status="Next question >",
                ),
            ],
            [AgentAction(thought="All pending items done", action="done", status="Done")],
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Complete pending questions in the current section and stop before Finish assessment",
        step_delay=0.0,
        non_interactive=True,
        auto_submit=False,
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        sleep_fn=sleeps.append,
    )
    result = runner.run()

    assert result.status == "done"
    assert screen.actions == [
        ("paste_code", "print(sum(map(int, input().split())))", 832, 321),
        ("click", 1008, 190),
        ("click", 1087, 189),
        ("click", 1091, 131),
    ]
    assert sleeps == [0.2, 1.6, 1.2, 1.5]


def test_prompts_cover_finish_assessment_modal_and_homework_loop() -> None:
    for prompt in (
        desktop_runner.SYSTEM_INSTRUCTIONS,
        desktop_runner.NVIDIA_SYSTEM_INSTRUCTIONS,
    ):
        assert "Finish assessment" in prompt
        assert "Confirm Finish assessment" in prompt
        assert "Open Homework" in prompt
        assert "AutoSubmit" in prompt

    assert "Homework" in web_runner.WEB_SYSTEM_INSTRUCTIONS
    assert "AutoSubmit" in web_runner.WEB_SYSTEM_INSTRUCTIONS


def test_desktop_runner_completes_finish_modal_and_navigates_to_homework_when_auto_submit(
    tmp_path: Path,
) -> None:
    from PIL import Image

    class NavigationScreen(FakeScreen):
        def capture_screenshot(
            self, step_index: int = 0, *, output_path: Path | None = None, window_only: bool = False
        ) -> Path:
            frame = output_path or tmp_path / f"step_{step_index}.png"
            Image.new("RGB", (1280, 803), (len(self.actions) * 48,) * 3).save(frame)
            return frame

        def extract_ocr_labels(self, path: Path, *, max_items: int = 120) -> list[dict]:
            if len(self.actions) == 2:
                return [{"text": "Homework", "x_norm": 31, "y_norm": 379}]
            if len(self.actions) == 3:
                return [{"text": "Homework", "x_norm": 125, "y_norm": 80}]
            return []

    screen = NavigationScreen(tmp_path)
    sleeps: list[float] = []
    planner = BatchVisionPlanner(
        [
            [
                AgentAction(
                    thought="18/18 complete and AutoSubmit ENABLED",
                    action="click",
                    x=1177,
                    y=131,
                    wait_ms=1200,
                    status="Finish assessment",
                )
            ],
            [
                AgentAction(
                    thought="Confirm finish modal",
                    action="click",
                    x=825,
                    y=476,
                    wait_ms=2200,
                    status="Confirm Finish assessment",
                )
            ],
            [
                AgentAction(
                    thought="Assessment finished; open Homework for remaining assignments",
                    action="click",
                    x=40,
                    y=304,
                    wait_ms=1500,
                    status="Open Homework",
                )
            ],
            [
                AgentAction(
                    thought="Start next pending homework assignment",
                    action="click",
                    x=980,
                    y=260,
                    wait_ms=1600,
                    status="Start Homework 2",
                )
            ],
            [
                AgentAction(
                    thought="All Homework assignments completed", action="done", status="Done"
                )
            ],
        ]
    )
    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Finish assessment and complete all Homework assignments",
        step_delay=0.0,
        auto_submit=True,
        non_interactive=True,
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=planner,
        sleep_fn=sleeps.append,
    )
    result = runner.run()

    assert result.status == "done"
    assert screen.actions == [
        ("click", 1177, 131),
        ("click", 825, 476),
        ("click", 40, 304),
        ("click", 980, 260),
    ]
    assert sleeps == [1.2, 2.2, 1.5, 1.6]


def test_next_chevron_stall_alert_hints_finish_assessment_or_done(tmp_path: Path) -> None:
    screen = FakeScreen(tmp_path)
    seen_histories: list[list[dict[str, object]]] = []

    class NextLoopPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def next_actions(self, *, history, **kwargs):
            self.calls += 1
            seen_histories.append([dict(item) for item in history])
            if self.calls <= 2:
                return [
                    AgentAction(
                        thought="Click Next",
                        action="click",
                        x=1091,
                        y=131,
                        wait_ms=1500,
                        status="Next question >",
                    )
                ]
            return [AgentAction(thought="All N/N complete", action="done", status="Done")]

    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Complete assessment",
        step_delay=0.0,
        non_interactive=True,
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=NextLoopPlanner(),
        sleep_fn=lambda _: None,
    )
    result = runner.run()

    assert result.status == "done"
    assert any(
        item.get("action") == "stall_alert" and "Finish assessment" in str(item.get("status", ""))
        for item in seen_histories[2]
    )


def test_prompts_cover_wrong_answer_debugging_and_mcq_fix() -> None:
    for prompt in (
        desktop_runner.SYSTEM_INSTRUCTIONS,
        desktop_runner.NVIDIA_SYSTEM_INSTRUCTIONS,
    ):
        assert "WRONG ANSWER" in prompt
        assert "print(result)" in prompt
        assert "replace" in prompt

    assert "Wrong Answer" in web_runner.WEB_SYSTEM_INSTRUCTIONS
    assert "print(result)" in web_runner.WEB_SYSTEM_INSTRUCTIONS


def test_desktop_runner_catches_unchanged_run_loop_and_recovers_after_paste_fix(
    tmp_path: Path,
) -> None:
    screen = FakeScreen(tmp_path)
    seen_histories: list[list[dict[str, object]]] = []

    class WrongAnswerRecoverPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def next_actions(self, *, history, **kwargs):
            self.calls += 1
            seen_histories.append([dict(item) for item in history])
            if self.calls == 1:
                return [
                    AgentAction(
                        thought="Initial attempt",
                        action="paste_code",
                        x=832,
                        y=321,
                        code="print(*result)",
                        wait_ms=200,
                        status="Paste solution",
                    ),
                    AgentAction(
                        thought="Run initial code",
                        action="click",
                        x=1008,
                        y=190,
                        wait_ms=1600,
                        status="Click Run",
                    ),
                ]
            if self.calls == 2:
                return [
                    AgentAction(
                        thought="Scroll Test Result to inspect Expected",
                        action="scroll",
                        x=830,
                        y=660,
                        dy=-5,
                        wait_ms=400,
                        status="Scroll Test Result",
                    )
                ]
            if self.calls == 3:
                return [
                    AgentAction(
                        thought="Re-click Run",
                        action="click",
                        x=1008,
                        y=190,
                        wait_ms=1600,
                        status="Click Run",
                    )
                ]
            if self.calls == 4:
                return [
                    AgentAction(
                        thought="Fix list output format after WRONG ANSWER alert",
                        action="paste_code",
                        x=832,
                        y=321,
                        code="print(result)",
                        wait_ms=200,
                        status="Paste fixed solution",
                    ),
                    AgentAction(
                        thought="Re-run fixed code",
                        action="click",
                        x=1008,
                        y=190,
                        wait_ms=1600,
                        status="Re-run fixed code",
                    ),
                ]
            return [AgentAction(thought="All tests passed", action="done", status="Done")]

    cfg = desktop_runner.DesktopRunnerConfig(
        goal="Solve coding question",
        step_delay=0.0,
        non_interactive=True,
    )
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=WrongAnswerRecoverPlanner(),
        sleep_fn=lambda _: None,
    )
    result = runner.run()

    assert result.status == "done"
    assert any(
        item.get("action") == "stall_alert"
        and "WRONG ANSWER / UNCHANGED CODE" in str(item.get("status", ""))
        for item in seen_histories[3]
    )
    assert ("paste_code", "print(result)", 832, 321) in screen.actions


def test_format_ocr_hints_prioritizes_controls_and_nvidia_escalates_on_visual_unchanged(
    tmp_path: Path,
) -> None:
    import json as json_mod
    import struct

    hints = desktop_runner._format_ocr_hints(
        [
            {"text": "Problem Statement paragraph", "x_norm": 200, "y_norm": 400},
            {"text": "Submit", "x_norm": 849, "y_norm": 235},
            {"text": "Run", "x_norm": 788, "y_norm": 237},
        ]
    )
    assert hints.startswith('"Submit"@(849,235) | "Run"@(788,237)')

    shot = tmp_path / "step.jpg"
    sof0 = b"\xff\xc0" + struct.pack(">HBHH", 11, 8, 800, 1280) + b"\x03\x01\x11\x00"
    shot.write_bytes(b"\xff\xd8" + sof0 + b"\xff\xd9")

    from agent.nvidia_client import NvidiaChatClient

    sent_payloads: list[dict[str, object]] = []

    class RecordingSession:
        def post(self, url, json=None, timeout=60):  # noqa: A002
            sent_payloads.append(dict(json or {}))
            payload_text = '{"choices":[{"message":{"content":"{\\"thought\\":\\"ok\\",\\"actions\\":[{\\"action\\":\\"done\\"}]}"}}]}'

            class Resp:
                status_code = 200
                text = payload_text
                headers: dict[str, str] = {}

                def json(self_inner):
                    return json_mod.loads(self_inner.text)

            return Resp()

    client = NvidiaChatClient(api_key="nvapi-test", rpm=0, session=RecordingSession())
    planner = desktop_runner.NvidiaVisionPlanner(
        client=client,
        reasoning_model="nvidia/stronger-vl",
        auto_submit=True,
    )
    planner.next_actions(
        goal="Complete all",
        screenshot_path=shot,
        playbook_text="",
        history=[{"step": 1, "action": "visual_unchanged", "status": "No UI change"}],
        step_index=2,
        ocr_hints=hints,
    )
    assert sent_payloads[0]["model"] == "nvidia/stronger-vl"
    user_text = json_mod.dumps(sent_payloads[0]["messages"][1])  # type: ignore[index]
    assert "AutoSubmit: ENABLED" in user_text
    assert "VisionOCR(0..1000):" in user_text


def test_self_learning_skill_persists_effective_coords(tmp_path: Path, monkeypatch) -> None:
    store_path = tmp_path / "learned_coords.json"
    monkeypatch.setattr(desktop_runner, "DEFAULT_LEARNED_COORDS", store_path)

    desktop_runner._save_learned_coords({"Submit": [849, 305]}, store_path, scope="after_class")
    desktop_runner._save_learned_coords({"Submit": [928, 254]}, store_path, scope="web_dev")
    assert desktop_runner._load_learned_coords(store_path, scope="after_class") == {
        "Submit": [849, 305]
    }
    assert desktop_runner._load_learned_coords(store_path, scope="web_dev") == {
        "Submit": [928, 254]
    }
    assert desktop_runner._detect_layout_scope('"Live preview"@(800,300)', "") == "web_dev"
    assert desktop_runner._classify_skill_key("Submit coding solution") == "Submit"
    assert desktop_runner._classify_skill_key("Next question >") == "Next"
    assert desktop_runner._classify_skill_key("Click Run") == "Run"


def test_pre_paste_ast_guard_blocks_python_syntax_error(tmp_path: Path) -> None:
    screen = FakeScreen(tmp_path)
    seen_histories: list[list[dict[str, object]]] = []

    class SyntaxFixPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def next_actions(self, *, history, **kwargs):
            self.calls += 1
            seen_histories.append([dict(item) for item in history])
            if self.calls == 1:
                return [
                    AgentAction(
                        thought="Broken Python",
                        action="paste_code",
                        x=832,
                        y=321,
                        code="def f(:\n  pass",
                        status="Paste",
                    )
                ]
            return [AgentAction(thought="Done", action="done", status="Done")]

    cfg = desktop_runner.DesktopRunnerConfig(goal="Fix", step_delay=0.0, non_interactive=True)
    runner = desktop_runner.DesktopAgentRunner(
        cfg,
        screen=screen,  # type: ignore[arg-type]
        planner=SyntaxFixPlanner(),
        sleep_fn=lambda _: None,
    )
    res = runner.run()
    assert res.status == "done"
    assert screen.actions == []
    assert any("SyntaxError" in str(item.get("error", "")) for item in seen_histories[1])
