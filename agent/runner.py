"""Desktop Vision-Action Agent Loop using google-genai and ScreenController."""

from __future__ import annotations

import argparse
import ast
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from agent.hud import HudController
from agent.memory_store import DualLayerMemoryStore
from agent.nvidia_client import (
    DEFAULT_NVIDIA_MODEL,
    NvidiaChatClient,
    image_to_data_url,
)
from agent.safety import (
    ActionParseError,
    AgentAction,
    EmergencyStopError,
    EmergencyStopMonitor,
    evaluate_action_safety,
    parse_agent_actions,
)
from agent.screen import PROJECT_ROOT, ScreenController, _normalize_app_name
from agent.verifier import LoopBreaker, verify_action_effect

DEFAULT_PROVIDER = "nvidia"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MODEL = DEFAULT_NVIDIA_MODEL
DEFAULT_PLAYBOOK = PROJECT_ROOT / "playbook.md"
DEFAULT_LEARNED_COORDS = PROJECT_ROOT / "state" / "learned_coords.json"


def _detect_layout_scope(text: str, goal: str = "") -> str:
    combined = f"{text} {goal}".lower()
    if "live preview" in combined or "index.html" in combined or "web dev" in combined:
        return "web_dev"
    if "after class" in combined or "after-class" in combined:
        return "after_class"
    if "in-class review" in combined or "not graded" in combined:
        return "review"
    return "python"


def _load_learned_coords(
    path: Path = DEFAULT_LEARNED_COORDS, scope: str = "python"
) -> dict[str, list[int]]:
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        scoped = data.get(scope)
        if isinstance(scoped, dict):
            return scoped
        return {k: v for k, v in data.items() if isinstance(v, list)}
    except Exception:
        return {}


def _save_learned_coords(
    data: dict[str, list[int]], path: Path = DEFAULT_LEARNED_COORDS, scope: str = "python"
) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = raw
        existing[scope] = data
        path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    except Exception:
        pass


def _classify_skill_key(label: str) -> str | None:
    label_lower = label.lower()
    if "finish" in label_lower:
        return "Finish"
    if "submit" in label_lower:
        return "Submit"
    if "next" in label_lower or "'>'" in label_lower:
        return "Next"
    if "run" in label_lower:
        return "Run"
    if "homework" in label_lower:
        return "Homework"
    return None

SYSTEM_INSTRUCTIONS = """You are a fast, careful macOS Desktop Assignment Automation Agent.
Analyze the screenshot (scaled 1:1 to logical screen coordinates), goal, history, and Portal Playbook.

Return ONLY JSON matching this schema:
{
  "verify": "1-sentence verification of the answer or target UI state before acting",
  "thought": "brief reasoning",
  "status": "short progress summary",
  "actions": [
    {
      "action": "click|scroll|paste_code|key|done|ask_user",
      "x": 0,
      "y": 0,
      "dy": 0,
      "code": "",
      "key": "",
      "wait_ms": 200,
      "status": "step label"
    }
  ]
}

Speed & Accuracy Rules:
1. Batch deterministic consecutive actions in ONE response whenever safe:
   - Coding question — State 1 (editor shows "# write your code here" / starter template — ALWAYS solve even if a past "Solved" badge appears!): emit [paste_code(editor x=832, y=321, code), click(Run, wait_ms=1600)] in one batch!
   - HTML/CSS Web Dev Questions (3-pane layout: Description | MIDDLE Code Editor | Right Live preview; NO Run button!):
     * Code Editor is in the MIDDLE pane (x=520, y=450 px), NOT the right Live preview pane!
     * Paste HTML into `index.html` (x=520, y=450), then click the CSS/JS tab (e.g. `layout.css` / `style.css` around x=510, y=254, wait_ms=250) -> paste CSS into the middle editor (x=520, y=450), then click the red `Submit` button (x=1188, y=204, wait_ms=2200, status="Submit coding solution").
   - Coding question — State 2 (sample tests passed e.g. "2/2 tests passed", NO green "Solved" badge next to difficulty, active coding pill NOT a green checkmark, button does NOT say "Submitting..."): emit click(Submit x=1087, y=189, wait_ms=2200, status="Submit coding solution"). NEVER skip straight to Next '>' before submitting, and NEVER write "submit assessment" or "final submit".
   - Coding question — State 3 (button shows "Submitting...", "Grading...", or "Running..." spinner): DO NOT click Submit or Run! Emit scroll(x=640, y=402, dy=0, wait_ms=1600, status="Waiting for test/grading results").
   - Coding question — State 4 (ALREADY SUBMITTED — ANY of: green "Solved · X/X test cases passed" badge next to difficulty, "Hidden X/X" shown in Test Result, OR active coding pill is a green checkmark): NEVER click Submit or Run again! Immediately emit click(Next '>' x=1091, y=131, wait_ms=1500, status="Next question >").
   - Coding question — State 5 (WRONG ANSWER / FAILED TESTS / ERROR after Run or Submit — e.g. "0/2 tests passed", "1/2 tests passed", "Wrong answer", "Runtime error", "SyntaxError", "Time limit exceeded", or partial hidden cases without green "Solved" badge):
     * NEVER click Run or Submit again on unchanged broken code!
     * Compare Output vs Expected and check tracebacks in Test Result (if cut off, scroll inside Test Result around x=830, y=660, dy=-5, wait_ms=400).
     * Double-check output format against Case 1 Expected (Python list `print(result)` like `[1, 2, 3]` vs space-separated `print(*result)`, exact string casing, float precision) and multi-line vs single-line stdin parsing.
     * Emit [paste_code(editor x=832, y=321, code=COMPLETE_FIXED_CODE), click(Run x=1008, y=190, wait_ms=1600, status="Re-run fixed code")] in one batch (`paste_code` uses Cmd+A + Cmd+V to replace the full file). Only emit ask_user if 4+ fixes still fail.
   - Multi-section assessments: NEVER emit action="done" just because the left pane says "QUESTION 2 OF 4" / "QUESTION 4 OF 4" if the top bar (e.g. CODING 1..4 · QUIZ 1..14) still has unanswered pills — click '>' after Solved to continue.
   - MCQ: if option D or the bottom status line is clipped, scroll down first (dy=-5). Otherwise verify math/logic carefully and batch [click(option row, wait_ms=250), click(Next '>', wait_ms=650)] in ONE step! Always visually aim at the '>' chevron inside the '< >' pill immediately LEFT of the red 'Finish'/'Finish assessment' button (and RIGHT of 'Mark for review' — never click 'Mark for review'!).
   - Skeleton loader: if the question body shows gray placeholder bars with no text yet, DO NOT click Next '>' — wait cleanly by emitting scroll(x=640, y=380, dy=0, wait_ms=900, status="Waiting for question to load").
   - Drag & drop matching: click source piece then click its inline pill in one batch if both positions are deterministic.
   - Completing & Finishing an Assessment: NEVER click Next '>' repeatedly on the final question when '>' is disabled and the top bar shows N/N answered (e.g. 18/18: all CODING green checkmarks, all QUIZ checkmarks). If any top-bar circle is still empty/unanswered, click that circle directly along y=131. Once ALL N/N questions are answered:
     * If AutoSubmit is DISABLED in prompt context: emit action="done" (stop before Finish assessment).
     * If AutoSubmit is ENABLED in prompt context: click red "Finish assessment" (1177, 131, wait_ms=1200, status="Finish assessment"), then on the confirmation modal visually click the modal confirm Finish/Submit button (around 825, 476 — verify visually in the modal!, wait_ms=2200, status="Confirm Finish assessment").
   - Homework Loop (when goal asks to complete all assignments / Homework):
     * After finishing an assessment (results screen or unlocked sidebar without the "Exam in progress" banner), click "Homework" in the left sidebar (x=40, y=304, wait_ms=1500, status="Open Homework") — or click "< Back" (x=113, y=101, wait_ms=1200) if needed.
     * On Homework: if a "Pending"/"To Do" filter tab exists, click it; otherwise open the topmost pending/incomplete assignment ("Start", "Continue", "Resume", "Attempt", or incomplete status, wait_ms=1600).
     * If visible cards are all Completed/Submitted and the Homework badge > 0 (or bottom not reached), scroll down (x=640, y=450, dy=-6, wait_ms=700, status="Scroll Homework list").
     * Emit action="done" ONLY when zero pending Homework assignments remain (Homework badge gone/0 or Pending list empty), or when a single-assignment goal finishes submitting.
2. ALWAYS read exact pixel coordinates from `VisionOCR` (when present) or the yellow/blue pixel ruler — NEVER blindly reuse hardcoded coordinates when a notice banner shifts the toolbar! (In 1280px-wide windows: Homework tab is 40,304; '< Back' is 113,101; Run is ~1008,190 without banner or ~1008,245 with 'after-class' banner; green Submit is ~1087,189 without banner or ~1087,245 with banner; '>' is ~1091,131 or ~1155,131; Finish assessment is ~1177,131; modal Finish is ~825,476).
3. If History contains a STALL ALERT or ALREADY SUBMITTED alert, NEVER repeat Submit or Run — advance with Next '>' (1091, 131) or, if at N/N final question, handle Finish assessment / done.
4. Keep "wait_ms" minimal (150-300ms for clicks, 2200ms after Submit/modal confirm, 1500-1600ms after Run or Next question, 0ms for done/ask_user).
5. For action="key", "key" MUST be strictly one of: "return", "tab", "esc", "selectall", "backspace" (never type words or app names with "key").
6. If the screenshot shows Terminal or another window instead of the target app, or shows a login/2FA/CAPTCHA gate, emit action="ask_user" with status explaining what is on screen.
7. NEVER bypass login, 2FA, CAPTCHA, or security controls; emit action="ask_user" instead.
8. Only click irreversible "Finish assessment", "Submit all", or modal "Finish" when AutoSubmit is ENABLED (or the user confirms) and all questions are completed; green toolbar "Submit" is question-level ONLY and safe to click once tests pass.
9. Emit action="done" only when the user's goal is fully satisfied.
"""

NVIDIA_SYSTEM_INSTRUCTIONS = """You are a fast, careful macOS Desktop Assignment Automation Agent.
Analyze the screenshot, goal, and step history.

Return ONLY JSON matching this schema:
{
  "verify": "1-sentence verification of the answer or target UI state before acting",
  "thought": "brief reasoning",
  "status": "short progress summary",
  "actions": [
    {
      "action": "click|scroll|paste_code|key|done|ask_user",
      "x": 0,
      "y": 0,
      "dy": 0,
      "code": "",
      "key": "",
      "wait_ms": 200,
      "status": "step label"
    }
  ]
}

Coordinate & Execution Rules:
1. ALL (x, y) coordinates MUST be normalized 0..1000 integers relative to the attached screenshot:
   - (0, 0) is top-left, (1000, 1000) is bottom-right.
   - Aim at the exact geometric center of the target option row, radio circle, button, or code editor.
   - Verify the active tab/question header matches the goal before acting; if confidence is low or UI is ambiguous, emit action="ask_user" instead of guessing.
   - Verified uGSOT Student 0..1000 button centers (ALWAYS prefer `VisionOCR(0..1000)` coordinates when present, and visually verify on the current frame — notice banners shift Run/Submit down!):
     * Left sidebar Homework tab (with pending count badge): x=31, y=378
     * Header '< Back' button: x=88, y=126
     * Code editor pane: x=680, y=420
     * Run button (Code toolbar): x=788, y=237 (shifts down to y=305 when 'after-class' notice banner is shown!)
     * Green Submit button (Code toolbar, question-level ONLY — safe & required): x=849, y=235 (shifts down to y=305 with notice banner!)
     * Next '>' chevron (top header bar, ALWAYS inside the '< >' pill immediately LEFT of red Finish / Finish assessment and vertically aligned on the EXACT SAME y row as 'Mark for review' / 'Finish assessment'): around x=852 with 'Finish assessment' (or x=902 with shorter 'Finish' button), y=163..214 — NEVER blindly reuse a stale Learned:Next if it's above the bar!
     * Red Finish assessment button (top-right): x=920, y=163
     * Confirmation modal Finish/Confirm button: around x=645, y=593 (ALWAYS verify button center visually in the dialog!)
2. Strict Coding Question Sequence (Run -> Submit -> Wait if Submitting -> Next question):
   - State A (HIGHEST PRIORITY — editor shows "# write your code here" / starter template, EVEN IF a past "Solved · 10/10" badge is shown!): ALWAYS solve it! Emit [paste_code(x=680, y=420, code=..., wait_ms=200), click(Run via VisionOCR/toolbar, wait_ms=1600, status="Click Run")] in one batch.
   - HTML/CSS Web Dev Questions (3-pane layout: Left Description | MIDDLE Code Editor | Right Live preview; NO Run button!):
     * CRITICAL: The Code Editor is in the MIDDLE pane at **x=406, y=560** (NOT x=680 — x=680 clicks the Live preview!).
     * Step 1: `paste_code(x=406, y=560, code=HTML)` into the active `index.html` tab.
     * Step 2: Click the CSS file tab (e.g. `layout.css` / `style.css` via VisionOCR or around x=398, y=317, wait_ms=250), then `paste_code(x=406, y=560, code=CSS)` into the middle editor.
     * Step 3: Click the red `Submit` button (via VisionOCR `"Submit"` or x=928, y=254, wait_ms=2200, status="Submit coding solution"), then click `Next '>'`.
   - State B (sample tests passed e.g. "2/2 tests passed" / "Samples 2/2", NO green "Solved · ..." badge next to difficulty, active coding pill is NOT a green checkmark, and button does NOT say "Submitting..."):
     * Click the green Submit button ONCE: emit [click(x=849, y=235, wait_ms=2200, status="Submit coding solution")].
     * NEVER skip straight from sample "tests passed" to Next '>'!
     * NEVER write "submit assessment" or "final submit" in thought/status for question-level Submit — always write "Submit coding solution".
   - State C (button says "Submitting...", "Grading...", or "Running..." with a spinner):
     * DO NOT click Submit or Run! Wait cleanly by emitting [scroll(x=500, y=500, dy=0, wait_ms=1800, status="Waiting for test/grading results")].
   - State D (ALREADY SUBMITTED — ONLY when the active coding pill in the top bar is a SOLID GREEN CHECKMARK, OR the `Test Result` tab is active AND shows `Hidden X/X`!):
     * NEVER click Next '>' if the active coding pill is gray/amber and `Test Result` is NOT showing `Hidden X/X` — even if code is in the editor or a past `Solved` badge is shown! If code is already in the editor and `Testcase` is active (no `Test Result` verdict yet), click `Run`!
     * When the active pill IS a solid green checkmark (or `Test Result` shows `Hidden X/X`), NEVER click Submit or Run again — emit [click(Next '>', wait_ms=1500, status="Next question >")].
   - State E (WRONG ANSWER / FAILED TESTS / ERROR after Run or Submit — e.g. "0/2 tests passed", "1/2 tests passed", "Wrong answer", "Runtime error", "SyntaxError", "Time limit exceeded", or partial score without green "Solved" badge):
     * NEVER click Run or Submit again without editing code first!
     * Read Output vs Expected and tracebacks in Test Result (if clipped, scroll Test Result around x=650, y=820, dy=-5, wait_ms=400).
     * Check output format vs Case 1 Expected (e.g. Python list `print(result)` like `[1, 2, 3]` vs space-separated `print(*result)`, string casing, newlines, stdin multi-line parsing).
     * Fix the whole script and emit [paste_code(x=680, y=420, code=COMPLETE_FIXED_CODE, wait_ms=200), click(x=788, y=237, wait_ms=1600, status="Re-run fixed code")] in one batch. Only emit ask_user if 4+ fix attempts still fail.
   - Multi-section rule: if the top header shows remaining pills (e.g. "CODING 1..4" and "QUIZ 1..14"), do NOT emit action="done" just because the left description says "QUESTION 2 OF 4" / "QUESTION 4 OF 4" — after Solved, click Next '>' to reach the remaining questions.
3. Other Question Types, Finish Assessment & Homework Queue:
   - MCQ: if option D or the bottom status line is clipped, scroll down first (x=500, y=500, dy=-5). Otherwise verify math/logic/code output step-by-step and batch [click(option row/radio, wait_ms=250), click(Next '>', wait_ms=650)] in ONE step! Visually aim at '>' immediately LEFT of the red 'Finish'/'Finish assessment' button (never on 'Mark for review'). If an already-saved option is wrong, click the right option row to replace it.
   - Skeleton loader: if the question body shows gray placeholder bars with no text yet, DO NOT click Next '>' — emit scroll(x=500, y=500, dy=0, wait_ms=900, status="Waiting for question to load").
   - Final Question / All N/N Questions Complete (e.g. "18/18" in top bar, all coding green checkmarks, all quiz checkmarks, '>' disabled on final question):
     * NEVER click disabled '>' repeatedly! If any top-bar circle lacks a checkmark, click that circle directly along y=163.
     * Once all N/N items are answered:
       - If AutoSubmit is DISABLED in prompt context: emit action="done" (stop before Finish assessment).
       - If AutoSubmit is ENABLED in prompt context: click red "Finish assessment" (x=920, y=163, wait_ms=1200, status="Finish assessment"). On the confirmation modal, visually click the modal confirm Finish/Submit button (around x=645, y=593, wait_ms=2200, status="Confirm Finish assessment"). If "Submitting..." appears, wait with scroll(dy=0, wait_ms=1400).
   - Homework Multi-Assignment Loop (when goal asks to complete all assignments / Homework):
     * If "Exam in progress" banner locks sidebar tabs, complete & Finish assessment first so sidebar tabs unlock.
     * After finishing an assessment (results/review screen or unlocked sidebar), click Homework in the left sidebar (x=31, y=378, wait_ms=1500, status="Open Homework"), or click '< Back' (x=88, y=126, wait_ms=1200) if sidebar is hidden.
     * On the Homework page: click a "Pending"/"To Do" tab if present, or click the topmost pending/incomplete assignment ("Start", "Continue", "Resume", "Attempt", or incomplete card, wait_ms=1600).
     * If visible assignments are all Completed/Submitted and the red Homework badge is non-zero (or scrollbar isn't at bottom), scroll down (x=500, y=500, dy=-6, wait_ms=700, status="Scroll Homework list").
     * Emit action="done" ONLY when zero pending Homework items remain (or when a single-assessment goal is submitted).
4. Keep "wait_ms" minimal (150-300ms for clicks, 2200ms after Submit/modal confirm, 1500-1600ms after Run or Next question, 0ms for done/ask_user).
5. For action="key", "key" MUST be strictly one of: "return", "tab", "esc", "selectall", "backspace" (never type words or app names with "key").
6. If History contains a STALL ALERT or ALREADY SUBMITTED alert, NEVER repeat the same stuck click (do not repeat Submit/Run or disabled '>') — check N/N completion, click Finish assessment if AutoSubmit ENABLED, or click an unanswered pill.
7. NEVER bypass login, 2FA, CAPTCHA, or security controls; emit action="ask_user" instead.
8. Only click irreversible "Finish assessment", "Submit all", or modal "Finish" when AutoSubmit is ENABLED and all questions are completed; green toolbar "Submit" is question-level ONLY and required once tests pass.
9. Emit action="done" only when the user's goal is fully satisfied.
"""


class VisionPlanner(Protocol):
    """Protocol for a planner that turns screenshot + context into AgentAction(s)."""

    def next_action(
        self,
        *,
        goal: str,
        screenshot_path: Path,
        playbook_text: str,
        history: list[dict[str, Any]],
        step_index: int,
    ) -> AgentAction:
        """Decide the next single AgentAction given current screen state."""


def load_playbook(playbook_path: Path | None = None) -> str:
    """Load portal playbook markdown text, returning empty string if missing."""
    target = Path(playbook_path or DEFAULT_PLAYBOOK)
    if not target.exists():
        return ""
    return target.read_text(encoding="utf-8")


def _read_image_size(image_path: Path) -> tuple[int, int] | None:
    """Return (width, height) from PNG or JPEG header bytes without external dependencies."""
    try:
        data = image_path.read_bytes()
    except OSError:
        return None
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return (w, h)
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        idx = 2
        while idx + 4 <= len(data):
            if data[idx] != 0xFF:
                idx += 1
                continue
            marker = data[idx + 1]
            idx += 2
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if idx + 2 > len(data):
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2) and idx + 7 <= len(data):
                h, w = struct.unpack(">HH", data[idx + 3 : idx + 7])
                return (w, h)
            idx += seg_len
    return None


def _format_ocr_hints(labels: list[dict[str, Any]], *, max_items: int = 24) -> str:
    """Format compact Vision OCR UI labels with normalized 0..1000 centers."""
    if not labels:
        return ""
    priority_words = (
        "run",
        "submit",
        "finish",
        "homework",
        "back",
        "start",
        "continue",
        "resume",
        "attempt",
        "solved",
        "wrong",
        "answer saved",
        "submitting",
        "tests passed",
        "pending",
        "confirm",
        "question",
    )
    prioritized: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for item in labels:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        low = text.lower()
        if any(tok in low for tok in priority_words):
            prioritized.append(item)
        else:
            others.append(item)
    selected = (prioritized + others)[:max_items]
    return " | ".join(
        f"{json.dumps(str(item['text']))}@({int(item['x_norm'])},{int(item['y_norm'])})"
        for item in selected
    )


def _build_vision_prompt(
    *,
    goal: str,
    step_index: int,
    screenshot_path: Path,
    playbook_text: str,
    history: list[dict[str, Any]],
    auto_submit: bool = False,
    ocr_hints: str = "",
) -> str:
    dims = _read_image_size(screenshot_path)
    dim_line = f"Image size: {dims[0]}x{dims[1]} px\n" if dims else ""
    auto_submit_line = (
        "AutoSubmit: ENABLED (when all N/N questions are completed, click Finish assessment and confirm modal Finish)\n"
        if auto_submit
        else "AutoSubmit: DISABLED (stop with action='done' before Finish assessment)\n"
    )
    ocr_line = f"VisionOCR(0..1000): {ocr_hints}\n" if ocr_hints else ""
    history_tail = history[-6:]
    return (
        f"Goal: {goal}\n"
        f"{auto_submit_line}"
        f"Step: {step_index}\n"
        f"{dim_line}"
        f"{ocr_line}"
        f"Playbook:\n{playbook_text or '(none)'}\n\n"
        f"History:{json.dumps(history_tail, separators=(',', ':'))}"
    )


def _action_item_schema() -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["click", "scroll", "paste_code", "key", "done", "ask_user"],
            },
            "x": {"type": "INTEGER"},
            "y": {"type": "INTEGER"},
            "dy": {"type": "INTEGER"},
            "code": {"type": "STRING"},
            "key": {"type": "STRING"},
            "wait_ms": {"type": "INTEGER"},
            "status": {"type": "STRING"},
        },
        "required": ["action"],
    }


def _batch_response_schema() -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            "thought": {"type": "STRING"},
            "status": {"type": "STRING"},
            "actions": {
                "type": "ARRAY",
                "items": _action_item_schema(),
            },
        },
        "required": ["thought", "actions"],
    }


def _scale_norm_1000_actions(
    actions: list[AgentAction],
    width: int,
    height: int,
) -> list[AgentAction]:
    """Convert normalized [0..1000] coordinates into exact image pixel coordinates."""
    scaled: list[AgentAction] = []
    for act in actions:
        if act.action in ("click", "scroll", "paste_code") and (act.x > 0 or act.y > 0):
            px = max(0, min(width - 1, round(act.x * width / 1000.0)))
            py = max(0, min(height - 1, round(act.y * height / 1000.0)))
            scaled.append(
                AgentAction(
                    thought=act.thought,
                    action=act.action,
                    x=px,
                    y=py,
                    dy=act.dy,
                    code=act.code,
                    key=act.key,
                    status=act.status,
                    wait_ms=act.wait_ms,
                )
            )
        else:
            scaled.append(act)
    return scaled


class NvidiaVisionPlanner:
    """Calls NVIDIA NIM multimodal models via `NVIDIA_API_KEY` using native 0..1000 coords."""

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        client: NvidiaChatClient | None = None,
        normalized_coords: bool = True,
        auto_submit: bool = False,
    ) -> None:
        self._client = client or NvidiaChatClient(
            api_key=api_key,
            base_url=base_url,
            model=model or DEFAULT_NVIDIA_MODEL,
        )
        self.model = self._client.model
        self.reasoning_model = reasoning_model or (
            DEFAULT_NVIDIA_MODEL if self.model != DEFAULT_NVIDIA_MODEL else None
        )
        self.normalized_coords = normalized_coords
        self.auto_submit = auto_submit

    def _should_escalate(self, history: list[dict[str, Any]]) -> bool:
        if not history:
            return False
        recent = history[-2:]
        return any(
            item.get("action") in ("stall_alert", "parse_error_retry", "visual_unchanged")
            for item in recent
        )

    def next_actions(
        self,
        *,
        goal: str,
        screenshot_path: Path,
        playbook_text: str,
        history: list[dict[str, Any]],
        step_index: int,
        ocr_hints: str = "",
    ) -> list[AgentAction]:
        data_url = image_to_data_url(screenshot_path)
        dims = _read_image_size(screenshot_path)
        playbook_for_prompt = "" if self.normalized_coords else playbook_text
        history_tail = history[-6:]
        auto_submit_line = (
            "AutoSubmit: ENABLED (when all N/N questions are completed, click Finish assessment and confirm modal Finish)\n"
            if self.auto_submit
            else "AutoSubmit: DISABLED (stop with action='done' before Finish assessment)\n"
        )
        ocr_line = f"VisionOCR(0..1000): {ocr_hints}\n" if ocr_hints else ""
        prompt = (
            f"Goal: {goal}\n"
            f"{auto_submit_line}"
            f"Step: {step_index}\n"
            + ocr_line
            + (f"Playbook:\n{playbook_for_prompt}\n\n" if playbook_for_prompt else "")
            + f"History:{json.dumps(history_tail, separators=(',', ':'))}"
        )
        sys_prompt = NVIDIA_SYSTEM_INSTRUCTIONS if self.normalized_coords else SYSTEM_INSTRUCTIONS
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]
        escalate = self._should_escalate(history)
        chosen_model = (self.reasoning_model or self.model) if escalate else self.model
        raw_text = self._client.complete(
            messages,
            model=chosen_model,
            disable_thinking=not escalate,
        )
        actions = parse_agent_actions(raw_text)
        if self.normalized_coords and dims is not None:
            return _scale_norm_1000_actions(actions, dims[0], dims[1])
        return actions

    def next_action(
        self,
        *,
        goal: str,
        screenshot_path: Path,
        playbook_text: str,
        history: list[dict[str, Any]],
        step_index: int,
    ) -> AgentAction:
        return self.next_actions(
            goal=goal,
            screenshot_path=screenshot_path,
            playbook_text=playbook_text,
            history=history,
            step_index=step_index,
        )[0]


class GeminiVisionPlanner:
    """Calls Gemini multimodal models via `google-genai` with low-latency config."""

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
            raise RuntimeError(
                "GEMINI_API_KEY environment variable is not set. "
                "Export GEMINI_API_KEY before running with --provider gemini."
            )
        self.model = model or os.environ.get("UGS_GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.minimal_thinking = minimal_thinking
        self.auto_submit = auto_submit
        self._disable_advanced_config = False

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "google-genai package is not installed. Run ./setup.sh --install-deps."
            ) from exc

        self._types = types
        self._client = genai.Client(api_key=resolved_key)

    def _build_config(self, *, use_advanced: bool) -> Any:
        kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_INSTRUCTIONS,
            "response_mime_type": "application/json",
            "response_schema": _batch_response_schema(),
            "temperature": 0.0,
            "max_output_tokens": 1536,
        }
        if use_advanced and self.minimal_thinking:
            kwargs["thinking_config"] = self._types.ThinkingConfig(
                thinking_level=self._types.ThinkingLevel.MINIMAL
            )
            kwargs["media_resolution"] = self._types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
        return self._types.GenerateContentConfig(**kwargs)

    def next_actions(
        self,
        *,
        goal: str,
        screenshot_path: Path,
        playbook_text: str,
        history: list[dict[str, Any]],
        step_index: int,
        ocr_hints: str = "",
    ) -> list[AgentAction]:
        image_bytes = screenshot_path.read_bytes()
        mime_type = (
            "image/jpeg" if screenshot_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        )
        prompt = _build_vision_prompt(
            goal=goal,
            step_index=step_index,
            screenshot_path=screenshot_path,
            playbook_text=playbook_text,
            history=history,
            auto_submit=self.auto_submit,
            ocr_hints=ocr_hints,
        )
        contents: list[Any] = [
            self._types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ]

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=self._build_config(use_advanced=not self._disable_advanced_config),
            )
        except Exception as exc:
            if not self._disable_advanced_config and (
                "thinking" in str(exc).lower() or "media_resolution" in str(exc).lower()
            ):
                self._disable_advanced_config = True
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self._build_config(use_advanced=False),
                )
            else:
                raise

        raw_text = getattr(response, "text", None) or ""
        return parse_agent_actions(raw_text)

    def next_action(
        self,
        *,
        goal: str,
        screenshot_path: Path,
        playbook_text: str,
        history: list[dict[str, Any]],
        step_index: int,
    ) -> AgentAction:
        return self.next_actions(
            goal=goal,
            screenshot_path=screenshot_path,
            playbook_text=playbook_text,
            history=history,
            step_index=step_index,
        )[0]


@dataclass
class DesktopRunnerConfig:
    """Configuration for the Desktop Vision-Action Agent Loop."""

    goal: str
    app_name: str = "uGSOT Student"
    provider: str = field(
        default_factory=lambda: os.environ.get("UGS_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    )
    model: str | None = field(default_factory=lambda: os.environ.get("UGS_MODEL"))
    reasoning_model: str | None = field(
        default_factory=lambda: os.environ.get("UGS_REASONING_MODEL")
    )
    playbook_path: Path = DEFAULT_PLAYBOOK
    max_steps: int = 40
    step_delay: float = 0.25
    auto_submit: bool = False
    dry_run: bool = False
    step_mode: bool = False
    non_interactive: bool = False
    fast_capture: bool = True
    grid_overlay: bool = False
    debug_replay: bool = False
    hud: bool = False
    strict_focus: bool = True
    restore_focus: bool = True


@dataclass
class RunResult:
    """Summary returned after a Desktop or Web runner execution completes or stops."""

    status: str
    steps_executed: int
    history: list[dict[str, Any]]
    stop_reason: str = ""


def _default_confirm(prompt_text: str) -> bool:
    answer = input(prompt_text).strip().lower()
    return answer in ("y", "yes")


def _default_step_prompt(prompt_text: str) -> str:
    return input(prompt_text).strip().lower()


def _format_completed_summary(history: list[dict[str, Any]]) -> str:
    if not history:
        return "  (no actions executed yet)"
    lines = []
    for item in history[-15:]:
        step = item.get("step", "?")
        act = item.get("action", "?")
        status = item.get("status") or item.get("thought") or ""
        lines.append(f"  - Step {step} [{act}]: {status[:120]}")
    return "\n".join(lines)


class DesktopAgentRunner:
    """Runs the screenshot -> Gemini vision -> safety check -> ui_helper loop."""

    def __init__(
        self,
        config: DesktopRunnerConfig,
        *,
        screen: ScreenController | None = None,
        planner: Any = None,
        confirm_fn: Callable[[str], bool] = _default_confirm,
        step_prompt_fn: Callable[[str], str] = _default_step_prompt,
        sleep_fn: Callable[[float], None] = time.sleep,
        memory_store: DualLayerMemoryStore | None = None,
    ) -> None:
        self.config = config
        self.screen = screen or ScreenController(
            app_name=config.app_name,
            fast_capture=config.fast_capture,
            strict_focus=config.strict_focus,
        )
        self.planner = planner
        self.confirm_fn = confirm_fn
        self.step_prompt_fn = step_prompt_fn
        self.sleep_fn = sleep_fn
        self.memory = memory_store or DualLayerMemoryStore()
        self.loop_breaker = LoopBreaker()
        self._last_image_size: tuple[int, int] | None = None
        self.monitor = EmergencyStopMonitor(corner_threshold=self.screen.corner_threshold)
        self.hud = (
            HudController(on_stop=lambda: self.monitor.trigger("Stopped from UGSOTOverlay HUD"))
            if config.hud
            else None
        )

    def _get_planner(self) -> Any:
        if self.planner is None:
            provider = (self.config.provider or DEFAULT_PROVIDER).lower()
            if provider == "nvidia":
                self.planner = NvidiaVisionPlanner(
                    model=self.config.model,
                    reasoning_model=self.config.reasoning_model,
                    auto_submit=self.config.auto_submit,
                )
            elif provider == "gemini":
                self.planner = GeminiVisionPlanner(
                    model=self.config.model,
                    auto_submit=self.config.auto_submit,
                )
            else:
                raise ValueError(
                    f"Unsupported provider {provider!r}; expected 'nvidia' or 'gemini'"
                )
        return self.planner

    def _assert_screen_safe(self) -> None:
        if self.config.dry_run:
            self.monitor.assert_safe()
            return
        if hasattr(self.screen, "ensure_safe_to_act"):
            self.monitor.assert_safe(verify_foreground=self.screen.ensure_safe_to_act)
        else:
            self.monitor.assert_safe(
                get_mouse_pos=self.screen.get_mouse_position,
                verify_foreground=self.screen.verify_foreground_app,
            )

    def _assert_corner_only(self) -> None:
        if self.config.dry_run or not hasattr(self.screen, "get_mouse_position"):
            self.monitor.assert_safe()
            return
        self.monitor.assert_safe(get_mouse_pos=self.screen.get_mouse_position)

    def _translate_action(self, action: AgentAction) -> AgentAction:
        offset_x, offset_y = getattr(self.screen, "last_capture_offset", (0, 0))
        if action.action not in ("click", "scroll", "paste_code"):
            return action
        if action.x == 0 and action.y == 0:
            return action
        scale_x, scale_y = 1.0, 1.0
        logical_size = getattr(self.screen, "last_capture_logical_size", None)
        img_size = getattr(self, "_last_image_size", None)
        if logical_size and img_size and img_size[0] > 0 and img_size[1] > 0:
            scale_x = logical_size[0] / img_size[0]
            scale_y = logical_size[1] / img_size[1]
        if offset_x == 0 and offset_y == 0 and scale_x == 1.0 and scale_y == 1.0:
            return action
        return AgentAction(
            thought=action.thought,
            action=action.action,
            x=round(action.x * scale_x) + offset_x,
            y=round(action.y * scale_y) + offset_y,
            dy=action.dy,
            code=action.code,
            key=action.key,
            status=action.status,
            wait_ms=action.wait_ms,
        )

    def _plan_actions(
        self,
        planner: Any,
        *,
        screenshot_path: Path,
        playbook_text: str,
        history: list[dict[str, Any]],
        step_idx: int,
        ocr_hints: str = "",
    ) -> list[AgentAction]:
        if hasattr(planner, "next_actions"):
            kwargs: dict[str, Any] = {
                "goal": self.config.goal,
                "screenshot_path": screenshot_path,
                "playbook_text": playbook_text,
                "history": history,
                "step_index": step_idx,
            }
            if ocr_hints and isinstance(planner, (NvidiaVisionPlanner, GeminiVisionPlanner)):
                kwargs["ocr_hints"] = ocr_hints
            return planner.next_actions(**kwargs)
        return [
            planner.next_action(
                goal=self.config.goal,
                screenshot_path=screenshot_path,
                playbook_text=playbook_text,
                history=history,
                step_index=step_idx,
            )
        ]

    def _execute_action(self, action: AgentAction) -> None:
        if self.config.dry_run:
            return
        if action.action == "click":
            self.screen.click(action.x, action.y)
        elif action.action == "scroll":
            self.screen.scroll(action.x, action.y, action.dy)
        elif action.action == "paste_code":
            target_x = action.x if action.x > 0 else None
            target_y = action.y if action.y > 0 else None
            self.screen.paste_code(action.code, x=target_x, y=target_y)
        elif action.action == "key":
            self.screen.key(action.key)

    def run(self) -> RunResult:
        """Execute the vision-action loop until done, user pause, or stop."""
        playbook_text = load_playbook(self.config.playbook_path)
        history: list[dict[str, Any]] = []
        planner = self._get_planner()

        if not self.config.dry_run:
            self.screen.ensure_accessibility()
            if self.config.strict_focus or (
                hasattr(self.screen, "get_window_info") and self.screen.get_window_info() is None
            ):
                self.screen.activate_app()
            self.screen.create_run_dir()

        self.monitor.install_signal_handler()
        if self.hud is not None:
            self.hud.start()
            self.hud.update("Idle", f"Target: {self.config.app_name}")
        last_click_xy: tuple[int, int] | None = None
        same_click_streak = 0
        coding_submit_streak = 0
        coding_run_streak = 0
        coding_paste_streak = 0
        last_action_kind = ""
        last_action_dy = 0
        layout_scope = _detect_layout_scope("", self.config.goal)
        learned_coords = _load_learned_coords(scope=layout_scope)
        pending_skill_learn: tuple[str, int, int] | None = None
        try:
            for step_idx in range(1, self.config.max_steps + 1):
                if self.hud is not None:
                    self.hud.wait_if_paused(stop_check=self._assert_corner_only)
                    self.hud.update("Observing", f"Step {step_idx}")
                if self.config.strict_focus:
                    self._assert_screen_safe()
                else:
                    self._assert_corner_only()

                t_cap0 = time.perf_counter()
                if not self.config.strict_focus:
                    screenshot_path = self.screen.capture_screenshot(
                        step_index=step_idx,
                        window_only=True,
                    )
                else:
                    screenshot_path = self.screen.capture_screenshot(step_index=step_idx)
                self._last_image_size = _read_image_size(screenshot_path)
                frame_unchanged = (
                    step_idx > 1
                    and not getattr(self.screen, "last_frame_changed", True)
                    and not (last_action_kind == "scroll" and last_action_dy == 0)
                )
                if pending_skill_learn is not None and not self.config.dry_run:
                    s_key, sx, sy = pending_skill_learn
                    if not frame_unchanged:
                        learned_coords[s_key] = [sx, sy]
                        _save_learned_coords(learned_coords, scope=layout_scope)
                    elif s_key in learned_coords:
                        del learned_coords[s_key]
                        _save_learned_coords(learned_coords, scope=layout_scope)
                    pending_skill_learn = None
                if frame_unchanged and (not history or history[-1].get("action") != "stall_alert"):
                    history.append(
                        {
                            "step": step_idx - 1,
                            "action": "visual_unchanged",
                            "status": (
                                "Previous action caused no visible UI change; inspect VisionOCR "
                                "coordinates and avoid repeating the exact same spot."
                            ),
                        }
                    )
                need_ocr = (
                    (step_idx == 1 and len(learned_coords) < 2)
                    or frame_unchanged
                    or any(
                        item.get("action")
                        in ("stall_alert", "parse_error_retry", "visual_unchanged")
                        for item in history[-2:]
                    )
                )
                ocr_hints = ""
                if (
                    need_ocr
                    and isinstance(planner, (NvidiaVisionPlanner, GeminiVisionPlanner))
                    and hasattr(self.screen, "extract_ocr_labels")
                ):
                    ocr_hints = _format_ocr_hints(self.screen.extract_ocr_labels(screenshot_path))
                    new_scope = _detect_layout_scope(ocr_hints, self.config.goal)
                    if new_scope != layout_scope:
                        layout_scope = new_scope
                        learned_coords = _load_learned_coords(scope=layout_scope)
                if learned_coords and isinstance(planner, (NvidiaVisionPlanner, GeminiVisionPlanner)):
                    learned_str = " | ".join(
                        f"Learned:{k}@({v[0]},{v[1]})" for k, v in sorted(learned_coords.items())
                    )
                    ocr_hints = f"{learned_str} | {ocr_hints}" if ocr_hints else learned_str
                rules_block, active_rule_ids = self.memory.format_rules_block(layout_scope)
                if rules_block and isinstance(planner, (NvidiaVisionPlanner, GeminiVisionPlanner)):
                    ocr_hints = f"{ocr_hints}\n{rules_block}" if ocr_hints else rules_block
                profile = self.memory.get_profile(layout_scope)
                planner_image = (
                    self.screen.annotate_screenshot_grid(screenshot_path)
                    if self.config.grid_overlay and hasattr(self.screen, "annotate_screenshot_grid")
                    else screenshot_path
                )
                cap_ms = (time.perf_counter() - t_cap0) * 1000.0

                t_llm0 = time.perf_counter()
                actions: list[AgentAction] | None = None
                last_parse_err: ActionParseError | None = None
                for _attempt in range(2):
                    try:
                        actions = self._plan_actions(
                            planner,
                            screenshot_path=planner_image,
                            playbook_text=playbook_text,
                            history=history,
                            step_idx=step_idx,
                            ocr_hints=ocr_hints,
                        )
                        last_parse_err = None
                        break
                    except ActionParseError as exc:
                        last_parse_err = exc
                        history.append(
                            {
                                "step": step_idx,
                                "action": "parse_error_retry",
                                "error": f"{exc}. Remember: key must be return|tab|esc|selectall|backspace.",
                            }
                        )
                if last_parse_err is not None or actions is None:
                    return RunResult(
                        status="error",
                        steps_executed=len(history),
                        history=history,
                        stop_reason=f"Model returned invalid action JSON: {last_parse_err}",
                    )
                llm_ms = (time.perf_counter() - t_llm0) * 1000.0

                t_exec0 = time.perf_counter()
                settle_ms = 0.0
                prev_app = ""
                if (
                    not self.config.dry_run
                    and not self.config.strict_focus
                    and self.config.restore_focus
                    and hasattr(self.screen, "get_frontmost_app")
                ):
                    try:
                        prev_app = self.screen.get_frontmost_app()
                    except Exception:
                        prev_app = ""

                try:
                    for sub_idx, raw_action in enumerate(actions):
                        if sub_idx > 0 and not self.config.dry_run and hasattr(self.screen, "wait_for_stable_frame"):
                            t_bset0 = time.perf_counter()
                            self.screen.wait_for_stable_frame(
                                max_wait_s=max(2.0, profile.post_click_settle_ms / 1000.0),
                                initial_delay_s=profile.post_click_settle_ms / 1000.0
                                if profile.layout_shift_detected
                                else 0.22,
                                poll_s=0.12,
                                window_only=not self.config.strict_focus,
                                sleep_fn=self.sleep_fn,
                            )
                            settle_ms += (time.perf_counter() - t_bset0) * 1000.0
                        action = self._translate_action(raw_action)
                        if sub_idx > 0 and self.config.strict_focus:
                            self._assert_screen_safe()
                        elif sub_idx > 0:
                            self._assert_corner_only()

                        decision = evaluate_action_safety(
                            action,
                            auto_submit=self.config.auto_submit,
                        )

                        if decision.force_ask_user:
                            history.append(
                                {
                                    "step": step_idx,
                                    "action": "ask_user",
                                    "thought": action.thought,
                                    "status": decision.reason,
                                }
                            )
                            return RunResult(
                                status="paused_auth",
                                steps_executed=len(history),
                                history=history,
                                stop_reason=decision.reason,
                            )

                        if decision.requires_confirmation:
                            summary = _format_completed_summary(history)
                            prompt_msg = (
                                f"\n[SAFETY GUARDRAIL] {decision.reason}\n"
                                f"Completed items summary:\n{summary}\n"
                                "Confirm final irreversible submission? [y/N]: "
                            )
                            approved = (
                                False
                                if self.config.non_interactive
                                else self.confirm_fn(prompt_msg)
                            )
                            if not approved:
                                history.append(
                                    {
                                        "step": step_idx,
                                        "action": "paused_final_submit",
                                        "thought": action.thought,
                                        "status": decision.reason,
                                    }
                                )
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
                                    "thought": action.thought,
                                    "status": action.status,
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
                                    "thought": action.thought,
                                    "status": action.status,
                                }
                            )
                            return RunResult(
                                status="ask_user",
                                steps_executed=len(history),
                                history=history,
                                stop_reason=action.status or action.thought,
                            )

                        if (
                            (self.config.debug_replay or self.config.dry_run)
                            and action.action in ("click", "scroll", "paste_code")
                            and hasattr(self.screen, "save_debug_replay")
                        ):
                            img_x = raw_action.x
                            img_y = raw_action.y
                            self.screen.save_debug_replay(
                                screenshot_path,
                                x=img_x,
                                y=img_y,
                                label=action.status or action.action,
                                step_index=step_idx,
                                sub_index=sub_idx,
                            )

                        if self.config.step_mode and not self.config.non_interactive:
                            step_choice = self.step_prompt_fn(
                                f"\n[STEP {step_idx}] Next action: {action.action} "
                                f"({action.x}, {action.y}) {action.status or ''}\n"
                                "Press Enter to execute, 's' to skip, or 'q' to quit: "
                            )
                            if step_choice in ("q", "quit"):
                                return RunResult(
                                    status="ask_user",
                                    steps_executed=len(history),
                                    history=history,
                                    stop_reason="Stopped by user in --step mode",
                                )
                            if step_choice in ("s", "skip"):
                                continue

                        if (
                            action.action == "paste_code"
                            and action.code.strip()
                            and not action.code.lstrip().startswith(("<", "/*", "@", "."))
                        ):
                            try:
                                ast.parse(action.code)
                            except SyntaxError as syn_err:
                                history.append(
                                    {
                                        "step": step_idx,
                                        "action": "parse_error_retry",
                                        "error": (
                                            f"Python SyntaxError at line {syn_err.lineno}: "
                                            f"{syn_err.msg}. Fix code before pasting."
                                        ),
                                    }
                                )
                                break

                        if self.hud is not None:
                            self.hud.update(
                                "Acting", f"Step {step_idx}: {action.status or action.action}"
                            )
                        self._execute_action(action)
                        last_action_kind = action.action
                        last_action_dy = action.dy
                        if action.action == "click":
                            if (
                                last_click_xy is not None
                                and abs(action.x - last_click_xy[0]) <= 4
                                and abs(action.y - last_click_xy[1]) <= 4
                            ):
                                same_click_streak += 1
                            else:
                                last_click_xy = (action.x, action.y)
                                same_click_streak = 1
                        else:
                            last_click_xy = None
                            same_click_streak = 0

                        label_lower = f"{action.status} {action.thought}".lower()
                        if action.action == "click" and self._last_image_size:
                            s_key = _classify_skill_key(label_lower)
                            iw, ih = self._last_image_size
                            if s_key and iw > 0 and ih > 0:
                                pending_skill_learn = (
                                    s_key,
                                    round(raw_action.x * 1000 / iw),
                                    round(raw_action.y * 1000 / ih),
                                )
                        is_next_click = action.action == "click" and (
                            "next" in label_lower or "'>'" in label_lower
                        )
                        is_submit_click = action.action == "click" and "submit" in label_lower
                        is_run_click = (
                            action.action == "click"
                            and not is_submit_click
                            and (
                                "run" in label_lower
                                or (
                                    abs(raw_action.x - 1008) <= 35 and abs(raw_action.y - 190) <= 25
                                )
                            )
                        )
                        if action.action == "paste_code":
                            coding_submit_streak = 0
                            coding_run_streak = 0
                            coding_paste_streak += 1
                        elif is_next_click:
                            coding_submit_streak = 0
                            coding_run_streak = 0
                            coding_paste_streak = 0
                        elif is_submit_click:
                            coding_submit_streak += 1
                        elif is_run_click:
                            coding_run_streak += 1

                        history.append(
                            {
                                "step": step_idx,
                                "action": action.action,
                                "x": action.x,
                                "y": action.y,
                                "dy": action.dy,
                                "key": action.key,
                                "thought": action.thought,
                                "status": action.status,
                            }
                        )
                        if coding_run_streak == 2:
                            history.append(
                                {
                                    "step": step_idx,
                                    "action": "stall_alert",
                                    "status": (
                                        "WRONG ANSWER / UNCHANGED CODE: Do NOT click Run again without "
                                        "editing code! Read Expected vs Output in Test Result (scroll Test "
                                        "Result at norm x=650, y=820 / px x=830, y=660 if clipped), fix "
                                        "formatting/logic bugs (e.g. list print(result) vs print(*result)), "
                                        "and emit [paste_code(editor, fixed_code), click(Run, wait_ms=1600)]."
                                    ),
                                }
                            )
                        elif coding_run_streak >= 4:
                            return RunResult(
                                status="ask_user",
                                steps_executed=len(history),
                                history=history,
                                stop_reason=(
                                    f"Stopped after {coding_run_streak} Run clicks without editing "
                                    "failing code."
                                ),
                            )
                        if coding_paste_streak == 3 and action.action == "paste_code":
                            history.append(
                                {
                                    "step": step_idx,
                                    "action": "stall_alert",
                                    "status": (
                                        "WRONG ANSWER RETRY #3: Re-read Input Format, Output Format, and "
                                        "Case 1 Expected carefully before pasting your next fix (check "
                                        "brackets/commas, stdin lines, edge cases)."
                                    ),
                                }
                            )
                        elif coding_paste_streak >= 6:
                            return RunResult(
                                status="ask_user",
                                steps_executed=len(history),
                                history=history,
                                stop_reason=(
                                    f"Stopped after {coding_paste_streak} code attempts on the same "
                                    "question without advancing."
                                ),
                            )
                        if coding_submit_streak == 2:
                            history.append(
                                {
                                    "step": step_idx,
                                    "action": "stall_alert",
                                    "status": (
                                        "ALREADY SUBMITTED: You already clicked coding Submit without editing "
                                        "code or advancing. Do NOT click Submit or Run again! If 'Solved' or a "
                                        "green checkmark pill is visible, click Next '>' immediately "
                                        "(norm x=852, y=163 / px x=1091, y=131). If 'Submitting...' is shown, "
                                        "wait with scroll(dy=0)."
                                    ),
                                }
                            )
                        elif coding_submit_streak >= 4:
                            return RunResult(
                                status="ask_user",
                                steps_executed=len(history),
                                history=history,
                                stop_reason=(
                                    f"Stopped after {coding_submit_streak} coding Submit clicks "
                                    "without advancing to the next question."
                                ),
                            )
                        if same_click_streak == 2:
                            near_next = (
                                "next" in label_lower
                                or "'>'" in label_lower
                                or (
                                    abs(raw_action.x - 1091) <= 30 and abs(raw_action.y - 131) <= 25
                                )
                            )
                            hint = (
                                "You clicked Next '>' repeatedly without changing questions. If all N/N "
                                "pills are complete on the final question, stop clicking '>' — click "
                                "'Finish assessment' if AutoSubmit is ENABLED, or emit action='done' if DISABLED; "
                                "otherwise click an unanswered question pill directly."
                                if near_next
                                else (
                                    f"STALL ALERT: Repeated click near ({raw_action.x}, {raw_action.y}). "
                                    "Do NOT click that exact coordinate again; visually inspect the screenshot "
                                    "(Next '>' is around x=1091, y=131 in 1280x640 window) or click a question number circle."
                                )
                            )
                            history.append(
                                {
                                    "step": step_idx,
                                    "action": "stall_alert",
                                    "status": hint,
                                }
                            )
                        elif same_click_streak >= 3:
                            return RunResult(
                                status="ask_user",
                                steps_executed=len(history),
                                history=history,
                                stop_reason=(
                                    f"Stopped after {same_click_streak} identical clicks near "
                                    f"({raw_action.x}, {raw_action.y}); UI did not advance."
                                ),
                            )

                        delay_s = (
                            action.wait_ms / 1000.0
                            if action.wait_ms is not None
                            else self.config.step_delay
                        )
                        is_nav_click = action.action == "click" and any(
                            tok in label_lower
                            for tok in ("next", "'>'", "finish", "homework", "back", "start", "continue", "submit")
                        )
                        if delay_s > 0 or is_nav_click:
                            t_settle0 = time.perf_counter()
                            if (
                                (delay_s >= 0.7 or is_nav_click)
                                and not self.config.dry_run
                                and hasattr(self.screen, "wait_for_stable_frame")
                            ):
                                self.screen.wait_for_stable_frame(
                                    max_wait_s=max(delay_s, 1.5) if is_nav_click else delay_s,
                                    initial_delay_s=0.45 if is_nav_click else 0.12,
                                    poll_s=0.15,
                                    window_only=not self.config.strict_focus,
                                    sleep_fn=self.sleep_fn,
                                )
                            elif delay_s > 0:
                                self.sleep_fn(delay_s)
                            settle_ms += (time.perf_counter() - t_settle0) * 1000.0
                finally:
                    if (
                        prev_app
                        and _normalize_app_name(prev_app)
                        != _normalize_app_name(self.config.app_name)
                        and hasattr(self.screen, "activate_named_app")
                    ):
                        try:
                            self.screen.activate_named_app(
                                prev_app, wait_seconds=1.0, settle_seconds=0.05
                            )
                        except Exception:
                            pass

                exec_ms = (time.perf_counter() - t_exec0) * 1000.0
                action_ms = max(0.0, exec_ms - settle_ms)
                layout_shift_ms = float(getattr(self.screen, "last_layout_shift_ms", 0.0))
                if layout_shift_ms > 50.0 and not self.config.dry_run:
                    self.memory.record_layout_shift(layout_scope, layout_shift_ms)
                verified = True
                last_act = actions[-1]
                if not self.config.dry_run and last_act.action in ("click", "paste_code"):
                    probe_after = screenshot_path.with_name(f".verify_{step_idx:03d}.jpg")
                    try:
                        self.screen.capture_screenshot(
                            output_path=probe_after,
                            window_only=not self.config.strict_focus,
                        )
                        v_res = verify_action_effect(
                            screenshot_path,
                            probe_after,
                            action_type=last_act.action,
                            x=raw_action.x,
                            y=raw_action.y,
                        )
                        verified = v_res.verified
                        if not verified:
                            self.memory.record_failure_episode(
                                app_scope=layout_scope,
                                failure_type=v_res.failure_type,
                                trigger=f"{last_act.action} {last_act.status or last_act.thought[:30]}",
                                mistake_to_avoid=f"Clicking ({raw_action.x},{raw_action.y}) had no UI effect",
                                correct_behavior="Wait for layout settle and target button center via VisionOCR",
                            )
                            history.append(
                                {
                                    "step": step_idx,
                                    "action": "stall_alert",
                                    "status": v_res.reason,
                                }
                            )
                    except Exception:
                        pass
                    finally:
                        probe_after.unlink(missing_ok=True)
                self.memory.reinforce_rules(active_rule_ids, succeeded=verified)
                if len(actions) > 1 and not self.config.dry_run:
                    self.memory.record_batch_outcome(layout_scope, verified)
                payload_kb = (
                    screenshot_path.stat().st_size / 1024.0 if screenshot_path.exists() else 0.0
                )
                if not self.config.dry_run:
                    print(
                        f"[step {step_idx}] actions={len(actions)} "
                        f"settle_ms={settle_ms:.0f} layout_shift_ms={layout_shift_ms:.0f} "
                        f"capture_encode_ms={cap_ms:.0f} payload_kb={payload_kb:.1f} "
                        f"llm_ms={llm_ms:.0f} action_ms={action_ms:.0f} "
                        f"verified={verified} batched={len(actions) > 1} "
                        f"active_learned_rules={len(active_rule_ids)}",
                        file=sys.stderr,
                    )

            return RunResult(
                status="max_steps_reached",
                steps_executed=len(history),
                history=history,
                stop_reason=f"Reached max_steps={self.config.max_steps}",
            )
        except EmergencyStopError as exc:
            if self.hud is not None:
                self.hud.update("Stopped", str(exc)[:60])
            if hasattr(self.screen, "release_modifiers"):
                try:
                    self.screen.release_modifiers()
                except Exception:
                    pass
            return RunResult(
                status="emergency_stop",
                steps_executed=len(history),
                history=history,
                stop_reason=str(exc),
            )
        finally:
            self.monitor.restore_signal_handler()
            if self.hud is not None:
                self.hud.close()
            if hasattr(self.screen, "close"):
                self.screen.close()


def add_desktop_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach Desktop Mode CLI arguments to a parser."""
    parser.add_argument("--goal", required=True, help="Assignment/task goal for the vision loop")
    parser.add_argument(
        "--app",
        "--target",
        dest="app",
        default="uGSOT Student",
        help="Target macOS application name (default: uGSOT Student)",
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
        help=f"Vision model ID (default: {DEFAULT_NVIDIA_MODEL} for nvidia, {DEFAULT_GEMINI_MODEL} for gemini)",
    )
    parser.add_argument(
        "--reasoning-model",
        default=os.environ.get("UGS_REASONING_MODEL"),
        help="Optional stronger NVIDIA model ID used automatically on retry/stall recovery",
    )
    parser.add_argument(
        "--playbook",
        type=Path,
        default=DEFAULT_PLAYBOOK,
        help="Path to portal playbook markdown file",
    )
    parser.add_argument("--max-steps", type=int, default=40, help="Maximum loop iterations")
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.25,
        help="Default seconds to wait after executing an action (default: 0.25)",
    )
    parser.add_argument(
        "--no-fast-capture",
        "--lossless-capture",
        action="store_true",
        help="Disable JPEG downscaling and capture full-resolution lossless PNGs",
    )
    parser.add_argument(
        "--debug-replay",
        action="store_true",
        help="Save crosshair replay screenshots (capped at 20 images) before each click/scroll",
    )
    parser.add_argument(
        "--hud",
        action="store_true",
        help="Show non-activating native macOS floating status HUD (bin/ugsot_overlay)",
    )
    parser.add_argument(
        "--strict-focus",
        action="store_true",
        help="Emergency-stop immediately if another app/tab is focused (default: keep running in background)",
    )
    parser.add_argument(
        "--no-restore-focus",
        action="store_true",
        help="Do not return focus to your previous app/tab after executing an input batch",
    )
    parser.add_argument(
        "--auto-submit",
        action="store_true",
        help="Allow clicking final irreversible 'Finish assessment' / 'Submit all' buttons",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Capture and plan without sending clicks or keystrokes",
    )
    parser.add_argument(
        "--step",
        action="store_true",
        help="Pause for Enter before executing each validated action",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not prompt on stdin for confirmations",
    )
    return parser


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Desktop Mode."""
    parser = argparse.ArgumentParser(
        prog="python -m agent.runner",
        description="UGSOT macOS Desktop Vision-Action Automation Runner",
    )
    return add_desktop_args(parser)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Desktop Mode."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = DesktopRunnerConfig(
        goal=args.goal,
        app_name=args.app,
        provider=args.provider,
        model=args.model,
        reasoning_model=args.reasoning_model,
        playbook_path=args.playbook,
        max_steps=args.max_steps,
        step_delay=args.step_delay,
        auto_submit=args.auto_submit,
        dry_run=args.dry_run,
        step_mode=args.step,
        non_interactive=args.non_interactive,
        fast_capture=not args.no_fast_capture,
        debug_replay=args.debug_replay,
        hud=args.hud,
        strict_focus=args.strict_focus,
        restore_focus=not args.no_restore_focus,
    )
    runner = DesktopAgentRunner(config)
    result = runner.run()
    print(
        f"Run finished: status={result.status} steps={result.steps_executed} reason={result.stop_reason}"
    )
    if config.dry_run and result.status == "max_steps_reached":
        return 0
    return 0 if result.status in ("done", "awaiting_confirmation", "ask_user") else 1


if __name__ == "__main__":
    sys.exit(main())
