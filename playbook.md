# UGSOT Portal Speed Playbook

## 1. Fastest Execution Modes
- **Web Browser (Playwright DOM Mode):** Fastest when logged into the web portal — allows direct DOM inspection, editor API `setValue` / clipboard paste, and direct radio `.click()` without screenshots.
- **macOS Desktop App (`uGSOT Student.app`):** Electron app with an opaque Accessibility tree (`System Events` sees only generic `group`/`button` containers) and no remote debugging port. Use compiled Swift `CGEvent` (`bin/ui_helper`) + `pbcopy` + `Cmd+A` + `Cmd+V` + `screencapture`.

## 2. Verified `uGSOT Student.app` Coordinates
**Important:** In default background mode, screenshots capture the `uGSOT Student` window only (`1280x640`, starting below the 29px macOS menu bar). Always output coordinates **in the screenshot's own pixel space** (the runner automatically adds the window's `(x, y)` screen offset).

### Window-Local (`1280x640` / `1280x803` screenshot — default mode)
- **Navigation Sidebar & Header (`1280x803`):**
  - Left sidebar `Homework` tab (with pending badge): `x = 40, y = 304` (`norm1000: (31, 378)`)
  - `< Back` button: `x = 113, y = 101` (`norm1000: (88, 126)`)
- **Top Assessment Bar (`y = 131`, stays pinned even when scrolled):**
  - Previous question `<`: `x = 1071, y = 131`
  - Next question `>`: `x = 1091, y = 131`
  - Question number circles (`1..18`): row along `y = 131` (can also be clicked directly to jump to the next question!)
  - `Finish assessment` (IRREVERSIBLE — enabled with `--auto-submit`): `x = 1177, y = 131` (`norm1000: (920, 163)`)
  - Modal confirm `Finish` (IRREVERSIBLE — enabled with `--auto-submit`): `x = 825, y = 476` (`norm1000: (645, 593)`) — verify button center visually inside dialog.
- **MCQ Radio Options:**
  - In `1280x803` window view without top banner, options A/B/C/D are typically centered around `y ≈ 318, 390, 463, 536` (shift down `+45px` if the `"Corrected after release"` banner is shown). Always read the exact vertical center of the desired option row from the screenshot and click around `x = 500` (option row) or `x = 1190` (radio circle), then verify blue border + red dot + `"Answer saved"` before clicking `>` (`1091, 131`).
  - If option D or `"Answer saved"` is partially clipped at the bottom, scroll down first (`scroll` `x=640, y=380, dy=-5`) before selecting!
- **Code Editor & Actions (`1280x803` assessment window, verified):**
  - Editor focus click: `x = 832, y = 321` (`norm1000: (680, 420)`) -> `Cmd+A` -> `Cmd+V`
  - `Run`: `x = 1008, y = 190` (`norm1000: (788, 237)`)
  - `Submit` (green question-level submit button, safe & required): `x = 1087, y = 189` (`norm1000: (849, 235)`)
  - Next question `>`: `x = 1091, y = 131` (`norm1000: (852, 163)`)
- **Drag & Drop Matching:**
  - Click the top-left piece (`x = 300, y = 363` when scrolled to top) to open the inline `-> <target>` pill grid directly underneath, then click the matching pill.

*(Note: If running with `--strict-focus` full-screen capture `1280x832`, add `+29` to `y`, e.g. top bar at `y = 160`.)*

## 3. Fluency, Latency & Verification Rules
- For MCQs:
  - Read the entire question and all options (scroll down if any option is clipped).
  - Verify math/logic/code output step-by-step carefully (for quantifier negation, flip every `∃ ↔ ∀` and negate the predicate).
  - Click the option once (`wait_ms: 250`), verify the blue border + red dot + `"Answer saved"` in the next screenshot, then click `>` (`x = 1091, y = 131`, `wait_ms: 1100`) to advance cleanly. If an already-saved option is wrong, click the correct option row directly to replace it before clicking `>`.
- For coding problems (5 states — NEVER loop on Run or Submit):
  - **State 1 (unsolved editor):** batch `[paste_code, click Run (x = 1008, y = 190, wait_ms: 1600)]` in one step.
  - **State 2 (sample tests passed, e.g. `2/2 tests passed`, NO green `Solved` badge next to difficulty, active pill NOT a green checkmark, button does NOT say `Submitting...`):** click the green question-level `Submit` button (`x = 1087, y = 189`, `wait_ms: 2200`, `status: "Submit coding solution"`) ONCE. Never skip straight to `>` and never use `"submit assessment"` in `status`/`thought`.
  - **State 3 (`Submitting...` or `Running...` spinner shown):** wait by emitting `scroll(dy=0, wait_ms=1400)` — do NOT click `Submit` or `Run` again.
  - **State 4 (already solved: green `Solved · X/X test cases passed` badge next to title, `Hidden X/X` in Test Result, or green checkmark on active pill):** NEVER click `Submit` or `Run` again — click `>` (`x = 1091, y = 131`, `wait_ms: 1500`) immediately! Do NOT emit `done` at `QUESTION 2 OF 4` if remaining top-bar section pills (`CODING` / `QUIZ`) are still pending.
  - **State 5 (WRONG ANSWER / FAILED TESTS / ERROR after Run or Submit — e.g. `0/2 tests passed`, `Wrong answer`, `Runtime error`, or partial score without `Solved`):** NEVER re-click `Run` or `Submit` on unchanged code! Scroll `Test Result` (`x = 830, y = 660, dy = -5`) if `Output`/`Expected` is clipped, compare against `Case 1` Expected (e.g., list `print(result)` like `[1, 2, 3]` vs space-separated `print(*result)`, stdin parsing, edge cases), then batch `[paste_code(x = 832, y = 321, fixed_code), click Run (x = 1008, y = 190, wait_ms: 1600)]`.
- For HTML/CSS problems:
  - If separate file tabs (`index.html`, `style.css`/`styles.css`, `script.js`) exist, click each tab (`wait_ms: 250`) and `paste_code` its content, then click `Run`. If single-file, embed `<style>...</style>` in `index.html`.
  - Match exact HTML tags, IDs, classes, text, and CSS property values/colors/units required by the prompt.
- For finishing assessments & completing all **Homework** assignments (with `--auto-submit`):
  - Never click disabled `>` repeatedly on the final question when the top bar shows `N/N` answered (e.g. `18/18`). Click any empty top-bar circle along `y = 131` if an item was skipped; once all `N/N` items are complete, click `Finish assessment` (`x = 1177, y = 131`, `norm1000: (920, 163)`, `wait_ms: 1200`), then visually click the modal confirm `Finish`/`Submit` button (around `x = 825, y = 476`, `norm1000: (645, 593)`, `wait_ms: 2200`).
  - Once an assessment finishes submitting and sidebar tabs unlock (or from results via `< Back` at `x = 113, y = 101`), click `Homework` in the left sidebar (`x = 40, y = 304`, `norm1000: (31, 378)`).
  - On `Homework`, filter `Pending`/`To Do` if present or click the topmost incomplete assignment (`Start` / `Continue` / `Resume` / `Attempt`). Scroll down (`dy = -6`) if visible cards are already `Completed`/`Submitted` while the Homework badge is > 0.
- If a previous click did not change the question or highlight, do NOT repeat the exact same coordinate — re-check the visual UI element position in the screenshot.
- NEVER bypass login/2FA/CAPTCHA screens; emit `ask_user` if authentication is required.
- NEVER click `Finish assessment` or modal `Finish` / `Submit all` unless `--auto-submit` is explicitly enabled and all questions in the assessment are complete.
