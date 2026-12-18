"""Probe Tier 1 (CDP), Tier 2 (AXUIElement / CGEventPostToPid), and Tier 3 capabilities for a target macOS app."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request


def probe_cdp(ports: tuple[int, ...] = (9222, 9223, 9229)) -> dict:
    for port in ports:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return {"available": True, "port": port, "browser": data.get("Browser", "")}
        except Exception:
            continue
    return {"available": False}


def probe_pid_and_window(app_name: str) -> dict:
    script = f'''
    tell application "System Events"
        set matchedProcs to every process whose name contains "{app_name}"
        if (count of matchedProcs) is 0 then
            return "NONE"
        end if
        set p to item 1 of matchedProcs
        set pidVal to unix id of p
        set winCount to count of windows of p
        return (pidVal as string) & "|" & (winCount as string)
    end tell
    '''
    res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=5)
    out = res.stdout.strip()
    if not out or out == "NONE":
        return {"running": False, "pid": None, "windows": 0}
    parts = out.split("|")
    return {"running": True, "pid": int(parts[0]), "windows": int(parts[1]) if len(parts) > 1 else 0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", default="uGSOT Student")
    args = parser.parse_args()

    cdp = probe_cdp()
    proc = probe_pid_and_window(args.app)
    recommended = (
        "tier_1_cdp"
        if cdp["available"]
        else ("tier_2_pid" if proc["running"] and proc["windows"] > 0 else "tier_3_idle_yield")
    )
    print(
        json.dumps(
            {
                "app": args.app,
                "tier_1_cdp": cdp,
                "target_process": proc,
                "recommended_tier": recommended,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
