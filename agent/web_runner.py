"""Optional Playwright DOM-based Web Portal Automation Runner using portal_turbo.js."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from agent.nvidia_client import DEFAULT_NVIDIA_MODEL, NvidiaAPIError, NvidiaChatClient
from agent.runner import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_PROVIDER,
    RunResult,
    _default_confirm,
    _format_completed_summary,
)
from agent.safety import (
    AgentAction,
    EmergencyStopError,
    EmergencyStopMonitor,
    evaluate_action_safety,
)
from agent.screen import PROJECT_ROOT

DEFAULT_TURBO_JS = PROJECT_ROOT / "portal_turbo.js"

WEB_SYSTEM_INSTRUCTIONS = """You are a fast Web Portal Assignment Automation Agent operating directly on DOM state.
Inspect the extracted DOM state (URL, page text, code editor type/contents, radio options, buttons) and return ONLY JSON:
{
  "thought": "brief reasoning",
  "status": "progress summary",
  "actions": [
    {
      "action": "select_radio|inject_code|click_button|done|ask_user",
      "target": "option text/index or button text",
      "code": "complete code if action is inject_code",
      "wait_ms": 150,
      "status": "step label"
    }
  ]
}

Speed & Accuracy Rules:
1. Batch deterministic consecutive actions in ONE response whenever safe:
   - Coding question: [inject_code(code), click_button("Run", wait_ms=1400)].
   - Once sample tests pass (and NOT yet "Solved"): click_button("Submit", wait_ms=2000, status="Submit coding solution") first (do NOT skip straight to Next; question-level Submit is safe and required).
   - If "Submitting..." / "Running..." is active, wait instead of re-clicking Submit/Run.
   - Once "Solved" / green checkmark / hidden test verdict is visible: click_button("Next", wait_ms=1200) immediately — NEVER click Submit or Run again.
   - If Run or Submit shows Wrong Answer / failed tests / error (NOT "Solved"): inspect actual vs expected/error output, fix the code bug (output format e.g. `print(result)` vs `print(*result)`, edge cases, stdin parsing), and emit [inject_code(fixed_code), click_button("Run", wait_ms=1400)] — NEVER re-click Run/Submit on unchanged code.
   - MCQ: verify math/code output step-by-step; select_radio matching the right answer (wait_ms=150) — or select a different radio to fix a wrong saved answer — then verify checked=true before clicking Next.
2. Never bypass login, password prompts, 2FA, or CAPTCHA. If hasPasswordInput is true or sign-in is required, emit action="ask_user".
3. Assessment Completion & Homework Queue:
   - Only click final "Finish assessment" / "Submit all" / modal "Finish" when AutoSubmit is ENABLED and all N/N questions in the current assessment are completed; otherwise emit action="done" right before it.
   - If the goal asks to complete all Homework assignments, after finishing an assessment navigate to Homework (or Back -> Homework), open the next pending/incomplete assignment ("Start"/"Continue"/"Resume"/"Pending"), and only emit action="done" once no pending assignments remain.
"""


@dataclass(frozen=True)
class WebAction:
    """Structured DOM action returned by the Web planner."""

    thought: str
    action: str
    target: str = ""
    code: str = ""
    status: str = ""
    wait_ms: int | None = None


class WebPlanner(Protocol):
    """Protocol for DOM-based planning."""

    def next_action(
        self,
        *,
        goal: str,
        dom_state: dict[str, Any],
        history: list[dict[str, Any]],
        step_index: int,
    ) -> WebAction:
        """Choose the next DOM action from extracted page state."""


def _parse_web_payload(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, str):
        text = raw.strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
        payload = json.loads(text)
    elif isinstance(raw, dict):
        payload = raw
    else:
        raise ValueError(f"Expected str or dict, got {type(raw).__name__}")
    if not isinstance(payload, dict):
        raise ValueError("Web action JSON root must be an object")
    return payload


def parse_web_action(raw: str | dict[str, Any]) -> WebAction:
    """Parse JSON string or dict into a validated WebAction."""
    payload = _parse_web_payload(raw)
    action = str(payload.get("action", "")).strip()
    valid = ("select_radio", "inject_code", "click_button", "done", "ask_user")
    if action not in valid:
        raise ValueError(f"Invalid web action {action!r}; expected one of {', '.join(valid)}")

    raw_wait = payload.get("wait_ms")
    wait_ms = None if raw_wait in (None, "") else max(0, int(round(float(raw_wait))))

    return WebAction(
        thought=str(payload.get("thought", "") or ""),
        action=action,
        target=str(payload.get("target", "") or ""),
        code=str(payload.get("code", "") or ""),
        status=str(payload.get("status", "") or ""),
        wait_ms=wait_ms,
    )


def parse_web_actions(raw: str | dict[str, Any]) -> list[WebAction]:
    """Parse either a single WebAction or a batched `actions` payload."""
    payload = _parse_web_payload(raw)
    if "actions" in payload and isinstance(payload["actions"], list):
        items = payload["actions"]
        if not items:
            raise ValueError("'actions' list must not be empty")
        top_thought = str(payload.get("thought", "") or "")
        top_status = str(payload.get("status", "") or "")
        out: list[WebAction] = []
        for item in items:
            merged = dict(item)
            if not merged.get("thought") and top_thought:
                merged["thought"] = top_thought
            if not merged.get("status") and top_status:
                merged["status"] = top_status
            out.append(parse_web_action(merged))
        return out
    return [parse_web_action(payload)]


def _to_safety_action(web_action: WebAction) -> AgentAction:
    """Map WebAction onto AgentAction so shared safety.py guardrails apply uniformly."""
    if web_action.action == "click_button":
        return AgentAction(
            thought=web_action.thought,
            action="click",
            status=f"{web_action.status} {web_action.target}".strip(),
        )
    if web_action.action == "inject_code":
        return AgentAction(
            thought=web_action.thought,
            action="paste_code",
            code=web_action.code or " ",
            status=web_action.status,
        )
    if web_action.action == "select_radio":
        return AgentAction(
            thought=web_action.thought,
            action="click",
            status=web_action.status,
        )
    return AgentAction(
        thought=web_action.thought,
        action="done" if web_action.action == "done" else "ask_user",
        status=web_action.status,
    )


class NvidiaWebPlanner:
    """Calls NVIDIA NIM models over extracted DOM state using `NVIDIA_API_KEY`."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        client: NvidiaChatClient | None = None,
        auto_submit: bool = False,
    ) -> None:
        self._client = client or NvidiaChatClient(
            api_key=api_key,
            base_url=base_url,
            model=model or DEFAULT_NVIDIA_MODEL,
        )
        self.model = self._client.model
        self.auto_submit = auto_submit

    def next_actions(
        self,
        *,
        goal: str,
        dom_state: dict[str, Any],
        history: list[dict[str, Any]],
        step_index: int,
    ) -> list[WebAction]:
        auto_submit_line = (
            "AutoSubmit: ENABLED (click Finish assessment & confirm Finish once all items complete)\n"
            if self.auto_submit
            else "AutoSubmit: DISABLED (stop with action='done' before Finish assessment)\n"
        )
        prompt = (
            f"Goal: {goal}\n"
            f"{auto_submit_line}"
            f"Step: {step_index}\n"
            f"DOM:{json.dumps(dom_state, separators=(',', ':'))}\n"
            f"History:{json.dumps(history[-6:], separators=(',', ':'))}"
        )
        messages = [
            {"role": "system", "content": WEB_SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ]
        raw_text = self._client.complete(messages, model=self.model)
        return parse_web_actions(raw_text)

    def next_action(
        self,
        *,
        goal: str,
        dom_state: dict[str, Any],
        history: list[dict[str, Any]],
        step_index: int,
    ) -> WebAction:
        return self.next_actions(
            goal=goal,
            dom_state=dom_state,
            history=history,
            step_index=step_index,
        )[0]


class GeminiWebPlanner:
    """Uses Gemini structured JSON output over extracted DOM state with low-latency config."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        minimal_thinking: bool = True,
        auto_submit: bool = False,
    ) -> None:
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
        self.model = model or os.environ.get("UGS_GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.minimal_thinking = minimal_thinking
        self.auto_submit = auto_submit
        self._disable_thinking_config = False

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "google-genai package is not installed. Run ./setup.sh --install-deps."
            ) from exc

        self._types = types
        self._client = genai.Client(api_key=resolved_key)

    def _build_config(self, *, use_thinking: bool) -> Any:
        schema = {
            "type": "OBJECT",
            "properties": {
                "thought": {"type": "STRING"},
                "status": {"type": "STRING"},
                "actions": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "action": {
                                "type": "STRING",
                                "enum": [
                                    "select_radio",
                                    "inject_code",
                                    "click_button",
                                    "done",
                                    "ask_user",
                                ],
                            },
                            "target": {"type": "STRING"},
                            "code": {"type": "STRING"},
                            "wait_ms": {"type": "INTEGER"},
                            "status": {"type": "STRING"},
                        },
                        "required": ["action"],
                    },
                },
            },
            "required": ["thought", "actions"],
        }
        kwargs: dict[str, Any] = {
            "system_instruction": WEB_SYSTEM_INSTRUCTIONS,
            "response_mime_type": "application/json",
            "response_schema": schema,
            "temperature": 0.1,
            "max_output_tokens": 1536,
        }
        if use_thinking and self.minimal_thinking:
            kwargs["thinking_config"] = self._types.ThinkingConfig(
                thinking_level=self._types.ThinkingLevel.MINIMAL
            )
        return self._types.GenerateContentConfig(**kwargs)

    def next_actions(
        self,
        *,
        goal: str,
        dom_state: dict[str, Any],
        history: list[dict[str, Any]],
        step_index: int,
    ) -> list[WebAction]:
        auto_submit_line = (
            "AutoSubmit: ENABLED (click Finish assessment & confirm Finish once all items complete)\n"
            if self.auto_submit
            else "AutoSubmit: DISABLED (stop with action='done' before Finish assessment)\n"
        )
        prompt = (
            f"Goal: {goal}\n"
            f"{auto_submit_line}"
            f"Step: {step_index}\n"
            f"DOM:{json.dumps(dom_state, separators=(',', ':'))}\n"
            f"History:{json.dumps(history[-6:], separators=(',', ':'))}"
        )
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=self._build_config(use_thinking=not self._disable_thinking_config),
            )
        except Exception as exc:
            if not self._disable_thinking_config and "thinking" in str(exc).lower():
                self._disable_thinking_config = True
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=self._build_config(use_thinking=False),
                )
            else:
                raise
        return parse_web_actions(getattr(response, "text", "") or "")

    def next_action(
        self,
        *,
        goal: str,
        dom_state: dict[str, Any],
        history: list[dict[str, Any]],
        step_index: int,
    ) -> WebAction:
        return self.next_actions(
            goal=goal,
            dom_state=dom_state,
            history=history,
            step_index=step_index,
        )[0]


@dataclass
class WebRunnerConfig:
    """Configuration for Playwright DOM-mode runner."""

    goal: str
    url: str = ""
    cdp_url: str = ""
    user_data_dir: Path | None = None
    turbo_js_path: Path = DEFAULT_TURBO_JS
    provider: str = field(
        default_factory=lambda: os.environ.get("UGS_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    )
    model: str | None = field(default_factory=lambda: os.environ.get("UGS_MODEL"))
    max_steps: int = 40
    step_delay: float = 0.15
    auto_submit: bool = False
    headless: bool = False
    non_interactive: bool = False


class WebAgentRunner:
    """Runs Playwright DOM automation using portal_turbo.js and shared safety guardrails."""

    def __init__(
        self,
        config: WebRunnerConfig,
        *,
        planner: Any = None,
        confirm_fn: Callable[[str], bool] = _default_confirm,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.planner = planner
        self.confirm_fn = confirm_fn
        self.sleep_fn = sleep_fn
        self.monitor = EmergencyStopMonitor()

    def _load_turbo_js(self) -> str:
        if not self.config.turbo_js_path.exists():
            raise FileNotFoundError(f"portal_turbo.js not found at {self.config.turbo_js_path}")
        return self.config.turbo_js_path.read_text(encoding="utf-8")

    def _ensure_turbo_loaded(self, page: Any, turbo_js: str) -> None:
        loaded = page.evaluate("() => Boolean(window.PortalTurbo)")
        if not loaded:
            page.evaluate(turbo_js)

    def _plan_actions(
        self,
        planner: Any,
        *,
        dom_state: dict[str, Any],
        history: list[dict[str, Any]],
        step_idx: int,
    ) -> list[WebAction]:
        if hasattr(planner, "next_actions"):
            return planner.next_actions(
                goal=self.config.goal,
                dom_state=dom_state,
                history=history,
                step_index=step_idx,
            )
        return [
            planner.next_action(
                goal=self.config.goal,
                dom_state=dom_state,
                history=history,
                step_index=step_idx,
            )
        ]

    def _execute_dom_action(self, page: Any, action: WebAction) -> None:
        if action.action == "select_radio":
            if action.target.isdigit():
                res = page.evaluate(
                    "(i) => window.PortalTurbo.selectOptionByIndex(i)", int(action.target)
                )
            else:
                res = page.evaluate(
                    "(t) => window.PortalTurbo.selectOptionByText(t)", action.target
                )
            ok = res.get("ok") if isinstance(res, dict) else bool(res)
            if not ok:
                err = res.get("error") if isinstance(res, dict) else ""
                raise RuntimeError(err or f"Could not find radio option matching {action.target!r}")
        elif action.action == "inject_code":
            res = page.evaluate("(c) => window.PortalTurbo.injectCode(c)", action.code)
            mode = res.get("matched") if isinstance(res, dict) else str(res)
            ok = res.get("ok") if isinstance(res, dict) else (mode != "none")
            if not ok or mode == "none":
                page.keyboard.press("Meta+A")
                page.keyboard.insert_text(action.code)
        elif action.action == "click_button":
            res = page.evaluate("(t) => window.PortalTurbo.clickButtonByText(t)", action.target)
            ok = res.get("ok") if isinstance(res, dict) else bool(res)
            if not ok:
                page.get_by_role("button", name=action.target).first.click()

    def _get_planner(self) -> Any:
        if self.planner is None:
            provider = (self.config.provider or DEFAULT_PROVIDER).lower()
            if provider == "nvidia":
                self.planner = NvidiaWebPlanner(
                    model=self.config.model,
                    auto_submit=self.config.auto_submit,
                )
            elif provider == "gemini":
                self.planner = GeminiWebPlanner(
                    model=self.config.model,
                    auto_submit=self.config.auto_submit,
                )
            else:
                raise ValueError(
                    f"Unsupported provider {provider!r}; expected 'nvidia' or 'gemini'"
                )
        return self.planner

    def run_on_page(self, page: Any) -> RunResult:
        """Execute the DOM loop on an already-open Playwright Page."""
        turbo_js = self._load_turbo_js()
        planner = self._get_planner()
        history: list[dict[str, Any]] = []

        self.monitor.install_signal_handler()
        try:
            for step_idx in range(1, self.config.max_steps + 1):
                self.monitor.assert_safe()
                self._ensure_turbo_loaded(page, turbo_js)
                dom_state: dict[str, Any] = page.evaluate(
                    "() => window.PortalTurbo.extractPageState()"
                )

                if dom_state.get("hasPasswordInput"):
                    return RunResult(
                        status="paused_auth",
                        steps_executed=len(history),
                        history=history,
                        stop_reason="Password/login input detected on page; sign in manually.",
                    )

                actions = self._plan_actions(
                    planner,
                    dom_state=dom_state,
                    history=history,
                    step_idx=step_idx,
                )

                for sub_idx, action in enumerate(actions):
                    if sub_idx > 0:
                        self.monitor.assert_safe()

                    decision = evaluate_action_safety(
                        _to_safety_action(action),
                        auto_submit=self.config.auto_submit,
                        target_label=action.target,
                        page_text=str(dom_state.get("bodyText", "")),
                    )

                    if decision.force_ask_user:
                        return RunResult(
                            status="paused_auth",
                            steps_executed=len(history),
                            history=history,
                            stop_reason=decision.reason,
                        )

                    if decision.requires_confirmation:
                        summary = _format_completed_summary(history)
                        prompt = (
                            f"\n[SAFETY GUARDRAIL] {decision.reason}\n"
                            f"Completed items summary:\n{summary}\n"
                            "Confirm final irreversible submission? [y/N]: "
                        )
                        approved = False if self.config.non_interactive else self.confirm_fn(prompt)
                        if not approved:
                            return RunResult(
                                status="awaiting_confirmation",
                                steps_executed=len(history),
                                history=history,
                                stop_reason=decision.reason,
                            )

                    if action.action == "done":
                        history.append(
                            {
                                "step": step_idx,
                                "action": "done",
                                "status": action.status,
                                "thought": action.thought,
                            }
                        )
                        return RunResult(
                            status="done",
                            steps_executed=len(history),
                            history=history,
                            stop_reason=action.status or "Goal completed",
                        )

                    if action.action == "ask_user":
                        history.append(
                            {
                                "step": step_idx,
                                "action": "ask_user",
                                "status": action.status,
                                "thought": action.thought,
                            }
                        )
                        return RunResult(
                            status="ask_user",
                            steps_executed=len(history),
                            history=history,
                            stop_reason=action.status or action.thought,
                        )

                    self._execute_dom_action(page, action)
                    history.append(
                        {
                            "step": step_idx,
                            "action": action.action,
                            "target": action.target,
                            "thought": action.thought,
                            "status": action.status,
                        }
                    )
                    delay_s = (
                        action.wait_ms / 1000.0
                        if action.wait_ms is not None
                        else self.config.step_delay
                    )
                    if delay_s > 0:
                        self.sleep_fn(delay_s)

            return RunResult(
                status="max_steps_reached",
                steps_executed=len(history),
                history=history,
                stop_reason=f"Reached max_steps={self.config.max_steps}",
            )
        except NvidiaAPIError as exc:
            return RunResult(
                status="provider_error",
                steps_executed=len(history),
                history=history,
                stop_reason=str(exc),
            )
        except EmergencyStopError as exc:
            return RunResult(
                status="emergency_stop",
                steps_executed=len(history),
                history=history,
                stop_reason=str(exc),
            )
        finally:
            self.monitor.restore_signal_handler()

    def run(self) -> RunResult:
        """Launch or attach Playwright browser and run the DOM automation loop."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "playwright package is not installed. Run ./setup.sh --install-deps."
            ) from exc

        with sync_playwright() as p:
            if self.config.cdp_url:
                browser = p.chromium.connect_over_cdp(self.config.cdp_url)
                context = browser.contexts[0] if browser.contexts else browser.new_context()
                page = context.pages[0] if context.pages else context.new_page()
            elif self.config.user_data_dir:
                context = p.chromium.launch_persistent_context(
                    str(self.config.user_data_dir),
                    headless=self.config.headless,
                )
                page = context.pages[0] if context.pages else context.new_page()
            else:
                browser = p.chromium.launch(headless=self.config.headless)
                context = browser.new_context()
                page = context.new_page()

            if self.config.url and (not page.url or page.url == "about:blank"):
                page.goto(self.config.url, wait_until="domcontentloaded")

            return self.run_on_page(page)


def add_web_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach Web Mode CLI arguments to a parser."""
    parser.add_argument("--goal", required=True, help="Assignment/task goal for DOM mode")
    parser.add_argument("--url", default="", help="Portal URL to open if not using --cdp-url")
    parser.add_argument("--cdp-url", default="", help="Attach to existing browser CDP endpoint")
    parser.add_argument("--user-data-dir", type=Path, default=None, help="Persistent profile dir")
    parser.add_argument(
        "--turbo-js", type=Path, default=DEFAULT_TURBO_JS, help="Path to portal_turbo.js"
    )
    parser.add_argument(
        "--provider",
        choices=["nvidia", "gemini"],
        default=os.environ.get("UGS_PROVIDER", DEFAULT_PROVIDER).lower(),
        help=f"Model API provider (default: {DEFAULT_PROVIDER}; uses NVIDIA_API_KEY)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("UGS_MODEL"),
        help=f"Model ID (default: {DEFAULT_NVIDIA_MODEL} for nvidia, {DEFAULT_GEMINI_MODEL} for gemini)",
    )
    parser.add_argument("--max-steps", type=int, default=40, help="Maximum DOM loop iterations")
    parser.add_argument(
        "--step-delay", type=float, default=0.15, help="Delay between DOM steps (default: 0.15)"
    )
    parser.add_argument("--headless", action="store_true", help="Run Chromium headless")
    parser.add_argument(
        "--auto-submit",
        action="store_true",
        help="Allow clicking final irreversible 'Finish assessment' / 'Submit all' buttons",
    )
    parser.add_argument("--non-interactive", action="store_true", help="Disable stdin prompts")
    return parser


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Web Mode."""
    parser = argparse.ArgumentParser(
        prog="python -m agent.web_runner",
        description="UGSOT Playwright DOM-Mode Assignment Automation Runner",
    )
    return add_web_args(parser)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Web Mode."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = WebRunnerConfig(
        goal=args.goal,
        url=args.url,
        cdp_url=args.cdp_url,
        user_data_dir=args.user_data_dir,
        turbo_js_path=args.turbo_js,
        provider=args.provider,
        model=args.model,
        max_steps=args.max_steps,
        step_delay=args.step_delay,
        auto_submit=args.auto_submit,
        headless=args.headless,
        non_interactive=args.non_interactive,
    )
    runner = WebAgentRunner(config)
    result = runner.run()
    print(
        f"Web run finished: status={result.status} steps={result.steps_executed} reason={result.stop_reason}"
    )
    return 0 if result.status in ("done", "awaiting_confirmation", "ask_user") else 1


if __name__ == "__main__":
    sys.exit(main())
