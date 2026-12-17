# UGSOT Desktop & Web Automation Agent — Antigravity Guide

Use this guide when operating or extending this repository on macOS inside Antigravity.

## Quick Setup for a New Mac
1. Build Swift helpers (`bin/ui_helper`, `bin/ugsot_overlay`) and create `.venv`:
   ```bash
   ./setup.sh --install-deps
   ```
2. Grant macOS permissions to the terminal/IDE host shown by `TERM_PROGRAM`:
   - **System Settings → Privacy & Security → Accessibility**
   - **System Settings → Privacy & Security → Screen Recording** (restart host app after enabling)
3. Verify readiness & API key:
   ```bash
   export NVIDIA_API_KEY="nvapi-..."
   .venv/bin/python -m agent.cli check
   make check-nim
   ```

## Canonical Commands
- **Run tests & lint:** `make lint && make test`
- **Dry-run preview (zero input sent):** `make dry-run`
- **Offline synthetic benchmark:** `make benchmark-fixtures && .venv/bin/python tests/replay_benchmark.py --dry-run-mock`
- **Live safe run (stops before Finish assessment):**
  ```bash
  .venv/bin/python -m agent.runner \
    --app "uGSOT Student" \
    --goal "Complete pending coding and quiz questions and stop before Finish assessment" \
    --non-interactive --debug-replay --hud --max-steps 60
  ```
- **Live autonomous Homework run (submits assessments & continues through Homework):**
  ```bash
  .venv/bin/python -m agent.runner \
    --app "uGSOT Student" \
    --goal "Finish the current assessment, confirm Finish, then open Homework and complete and Finish all pending assignments" \
    --auto-submit --non-interactive --debug-replay --hud --max-steps 250
  ```

## Architecture & Guardrails
- `native/ui_helper.swift` (`bin/ui_helper`): `CGEvent` click/scroll/paste/key, window discovery (`CGWindowListCopyWindowInfo`), `release-modifiers`, crosshair/grid helpers, and Apple `Vision` (`ocr`) normalized `0..1000` grounding.
- `native/ugsot_overlay.swift` (`bin/ugsot_overlay`): Floating `.hudWindow` status & Stop/Pause overlay (`--hud`).
- `agent/runner.py`: Canonical vision-action loop with `dHash` frame-change detection, on-demand Vision OCR hints on initial/stalled frames, 5-state coding workflow (`Run -> Submit -> Wait -> Solved -> Next` + `Wrong answer` repair), and repeat-action safety guards (`coding_run_streak`, `coding_paste_streak`, `coding_submit_streak`, `same_click_streak`).
- `agent/safety.py`: Enforces auth/2FA/CAPTCHA manual stop (`ask_user`) and blocks `Finish assessment` / confirmation modals unless `--auto-submit` is explicitly enabled.
- Never hardcode or commit API keys (`NVIDIA_API_KEY`, `GEMINI_API_KEY`).

## Session-Learned Rules
- Inspect `logs/replay/` and `logs/runs/` screenshots first before guessing why a live run misclicked or stalled.
- Prefer `VisionOCR(0..1000)` coordinates over hardcoded positions because notice banners and shorter `Finish` buttons shift toolbar targets.
- Verify the active project directory (`~/ugsot-agent` uses `agent.runner`) and `.venv/bin/ruff` availability before running lint/run commands.
- Guard `.env` auto-loading behind `not os.environ.get("PYTEST_CURRENT_TEST")` so credential-missing unit tests stay isolated.
