#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWIFT_SRC="${ROOT_DIR}/native/ui_helper.swift"
BIN_DIR="${ROOT_DIR}/bin"
BIN_OUT="${BIN_DIR}/ui_helper"

echo "==> Creating directories"
mkdir -p "${BIN_DIR}" "${ROOT_DIR}/logs/runs"

if ! command -v swiftc >/dev/null 2>&1; then
  echo "ERROR: swiftc not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 1
fi

echo "==> Compiling native/ui_helper.swift -> bin/ui_helper"
swiftc -O -warnings-as-errors "${SWIFT_SRC}" -o "${BIN_OUT}"
chmod +x "${BIN_OUT}"

if [[ -f "${ROOT_DIR}/native/ugsot_overlay.swift" ]]; then
  echo "==> Compiling native/ugsot_overlay.swift -> bin/ugsot_overlay"
  swiftc -O -warnings-as-errors "${ROOT_DIR}/native/ugsot_overlay.swift" -o "${BIN_DIR}/ugsot_overlay"
  chmod +x "${BIN_DIR}/ugsot_overlay"
fi

echo "==> Verifying ui_helper --help"
"${BIN_OUT}" --help >/dev/null

if [[ "${1:-}" == "--install-deps" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  if [[ ! -d "${ROOT_DIR}/.venv" ]]; then
    echo "==> Creating virtual environment at ${ROOT_DIR}/.venv"
    "${PYTHON_BIN}" -m venv "${ROOT_DIR}/.venv"
  fi
  echo "==> Installing Python dependencies"
  "${ROOT_DIR}/.venv/bin/pip" install --upgrade pip
  "${ROOT_DIR}/.venv/bin/pip" install -r "${ROOT_DIR}/requirements.txt"
  echo "==> Installing Playwright Chromium (optional)"
  "${ROOT_DIR}/.venv/bin/playwright" install chromium || true
fi

echo "==> Checking macOS Accessibility permission"
if "${BIN_OUT}" ax-check; then
  echo "    Accessibility: OK"
else
  echo "    WARNING: Accessibility not granted to this terminal/runner."
  echo "    Enable it in: System Settings > Privacy & Security > Accessibility"
fi

echo "==> Checking macOS Screen Recording permission"
if "${BIN_OUT}" screen-check; then
  echo "    Screen Recording: OK"
else
  echo "    WARNING: Screen Recording not granted to this terminal/runner."
  echo "    Enable it in: System Settings > Privacy & Security > Screen Recording"
fi

echo "==> Setup complete."
