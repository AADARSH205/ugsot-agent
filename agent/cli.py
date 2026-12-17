"""Unified CLI entrypoint for Desktop Mode, Web Mode, and macOS permission checks."""

from __future__ import annotations

import argparse
import os
import sys

from agent import runner as desktop_runner
from agent import web_runner
from agent.screen import ScreenController


def build_cli_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser with `desktop`, `web`, and `check` subcommands."""
    parser = argparse.ArgumentParser(
        prog="ugsot-agent",
        description="Local macOS Desktop & Web Assignment Automation Agent",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    check_p = subparsers.add_parser("check", help="Check Accessibility and ui_helper readiness")
    check_p.add_argument("--app", default="uGSOT Student", help="Target macOS application name")
    check_p.add_argument(
        "--prompt",
        action="store_true",
        help="Open macOS Accessibility permission prompt for the current terminal/IDE",
    )

    desktop_p = subparsers.add_parser("desktop", help="Run macOS Desktop Vision-Action Mode")
    desktop_runner.add_desktop_args(desktop_p)

    web_p = subparsers.add_parser("web", help="Run Playwright DOM Web Mode")
    web_runner.add_web_args(web_p)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.mode == "check":
        ctrl = ScreenController(app_name=args.app)
        ax_ok = ctrl.verify_accessibility(prompt=args.prompt)
        screen_ok = ctrl.verify_screen_recording()
        host_term = os.environ.get("TERM_PROGRAM") or "unknown"
        print(f"ui_helper: {ctrl.ui_helper_path}")
        print(f"Terminal/Host (TERM_PROGRAM): {host_term}")
        print(f"Accessibility trusted: {ax_ok}")
        print(f"Screen Recording trusted: {screen_ok}")
        if not ax_ok:
            print(
                "Tip: macOS grants Accessibility per parent GUI app. Enable your terminal/IDE "
                f"({host_term}) in System Settings > Privacy & Security > Accessibility, "
                "or re-run with `--prompt`.",
                file=sys.stderr,
            )
        return 0 if ax_ok else 1

    raw_args = list(argv) if argv is not None else sys.argv[1:]
    mode_args = raw_args[1:]
    if args.mode == "desktop":
        return desktop_runner.main(mode_args)
    if args.mode == "web":
        return web_runner.main(mode_args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
