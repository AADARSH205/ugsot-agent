# UGSOT Desktop & Web Assignment Automation Agent

Local macOS Desktop & Web automation agent powered by compiled Swift `CoreGraphics`/`AppKit` drivers, NVIDIA NIM (`NVIDIA_API_KEY`) or Google Gemini (`GEMINI_API_KEY`) vision/DOM planners, adaptive frame-stability polling, and strict submission/focus safety guardrails.

## 5-Step Quickstart

1. **Build native macOS helpers & install Python dependencies:**
   ```bash
   cd ugsot-agent
   ./setup.sh --install-deps
   ```
2. **Grant macOS Permissions** (for the terminal/IDE shown by `TERM_PROGRAM`):
   - **System Settings → Privacy & Security → Accessibility** → enable your terminal/IDE (`Apple_Terminal`, iTerm2, VS Code, Antigravity, etc.)
   - **System Settings → Privacy & Security → Screen Recording** → enable your terminal/IDE, then restart the terminal (`Cmd+Q`)
3. **Verify permissions & NIM connectivity:**
   ```bash
   export NVIDIA_API_KEY="your-nvidia-api-key"
   .venv/bin/python -m agent.cli check
   make check-nim
   ```
4. **Run a 1-step crosshair dry-run (zero clicks sent):**
   ```bash
   make dry-run
   ```
5. **Run live Desktop Mode (background-resilient) or Web Mode:**
   ```bash
   # Safe stop before Finish assessment (default):
   .venv/bin/python -m agent.runner \
     --app "uGSOT Student" \
     --goal "Complete pending coding and quiz questions and stop before Finish assessment" \
     --non-interactive --debug-replay --hud --max-steps 60

   # Full autonomous Homework loop (clicks Finish assessment + confirms modal):
   .venv/bin/python -m agent.runner \
     --app "uGSOT Student" \
     --goal "Finish the current assessment, confirm Finish, then open Homework and complete and Finish all pending assignments" \
     --auto-submit --non-interactive --debug-replay --hud --max-steps 250
   ```

## Architecture

- [native/ui_helper.swift](native/ui_helper.swift) → `bin/ui_helper`: Persistent `stdio` macOS input & Apple `Vision` OCR driver (`CGEvent`, `NSWorkspace`, `CGWindowListCopyWindowInfo`, `VNRecognizeTextRequest`, `ocr`, `annotate-grid`, `draw-crosshair`, `release-modifiers`).
- [native/ugsot_overlay.swift](native/ugsot_overlay.swift) → `bin/ugsot_overlay`: Non-activating floating `.hudWindow` status panel (`--hud`) with Pause/Resume/Stop controls.
- [agent/screen.py](agent/screen.py): Background window capture (`screencapture -l <wid>` with fullscreen fallback), adaptive settle polling (`wait_for_stable_frame`), 16×16 `dHash` frame-change detection, on-demand Vision OCR extraction, clipboard snapshot/restore, and crosshair replay buffer (`logs/replay/`, capped at 20 images).
- [agent/nvidia_client.py](agent/nvidia_client.py): Keep-alive NVIDIA NIM / OpenAI-compatible VLM client (`NVIDIA_BASE_URL`) with RPM token pacing (~40 RPM) and `429 Retry-After` backoff.
- [agent/safety.py](agent/safety.py): Action schema parser, auth/CAPTCHA bypass blocker, irreversible submission gate, and emergency stop monitor (`Cmd+Shift+Esc` / top-left corner).
- [agent/runner.py](agent/runner.py): Desktop vision-action loop with `0..1000` normalized + 2x Retina logical scaling, action batching, coding 5-state (`Run -> Submit -> Wait -> Solved -> Next` + `Wrong answer` code repair), `Finish assessment` + `Homework` loop, `--debug-replay`, `--reasoning-model`, and `--hud`.
- [agent/web_runner.py](agent/web_runner.py) + [portal_turbo.js](portal_turbo.js): Playwright DOM mode with Shadow DOM traversal, React controlled-input events, and structured `{ok, matched, detail, error}` results.
- [playbook.md](playbook.md): Verified `uGSOT Student` coordinates and portal rules.

## Local OpenAI-Compatible Models (Optional)
Point `NVIDIA_BASE_URL` at Ollama, vLLM, or LM Studio if running a local VLM:
```bash
export NVIDIA_BASE_URL="http://localhost:11434/v1"
export NVIDIA_API_KEY="local"
.venv/bin/python -m agent.runner --model "<your-local-vlm>" --goal "..." --app "uGSOT Student"
```

## Key CLI Flags & Developer Commands

- `--app "uGSOT Student"` (`--target`): Target macOS app name.
- `--step`: Pause for Enter (`Enter=run`, `s=skip`, `q=quit`) before each action.
- `--dry-run` / `--debug-replay`: Generate crosshair replay previews in `logs/replay/` (capped at 20 images).
- `--hud`: Launch non-activating `bin/ugsot_overlay` floating panel.
- `--reasoning-model <id>`: Stronger NIM model used automatically on stall, unchanged-frame, wrong-answer, or parse recovery.
- `--lossless-capture` (`--no-fast-capture`): Capture lossless PNGs instead of compressed JPEGs.
- `--strict-focus`: Abort immediately if you switch away from the target app (default keeps running in background).
- `--auto-submit`: Allow clicking `Finish assessment` / confirmation modal `Finish` / `Submit all`.
- `Makefile`: `make build`, `make test`, `make lint`, `make check-nim`, `make dry-run`, `make benchmark`.

## Troubleshooting

| Symptom | Cause | Fix |
|--------|-------|-----|
| `Accessibility trusted: False` | Parent terminal/IDE lacks TCC Accessibility grant | Run `.venv/bin/python -m agent.cli check --prompt` and enable your `TERM_PROGRAM` app in **System Settings → Privacy & Security → Accessibility**. |
| `Screen Recording trusted: False` | Terminal lacks Screen Recording grant | Enable your terminal app in **System Settings → Privacy & Security → Screen Recording**, then fully quit (`Cmd+Q`) and reopen Terminal. |
| `could not create image from window` | Target window minimized or on another Space | Unminimize or keep target window on a normal Desktop Space; the runner also auto-falls back to activating and capturing cleanly. |
| HTTP `410` / `404` on model ID | Provider deprecated a model | Run `make check-nim` to list live models and pass `--model <id>`. |
| HTTP `429` rate limit | Exceeded NIM RPM quota | Built-in `RateLimiter` (~40 RPM) + `Retry-After` backoff handles bursts automatically. |
| Misclicks on MCQ/UI controls | Need visual coordinate verification | Re-run with `--debug-replay --step` and inspect `logs/replay/replay_*.jpg` crosshairs. |
