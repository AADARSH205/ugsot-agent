"""Opt-in NVIDIA vision check. Sends a synthetic image only. Never runs input helpers."""

from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from agent.nvidia_client import NvidiaAPIError, NvidiaChatClient
from agent.runner import NvidiaVisionPlanner
from agent.safety import ActionParseError


def main() -> int:
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "example.png"
        image = Image.new("RGB", (640, 400), "white")
        draw = ImageDraw.Draw(image)
        draw.text(
            (60, 30),
            "Homework",
            fill="black",
            font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30),
        )
        image.save(path)
        try:
            planner = NvidiaVisionPlanner(client=NvidiaChatClient(timeout=20, max_429_retries=1))
            actions = planner.next_actions(
                goal="Read the heading. If it says Homework, return done. Otherwise ask_user. Do not interact.",
                screenshot_path=path,
                playbook_text="",
                history=[],
                step_index=1,
            )
        except (NvidiaAPIError, ActionParseError) as exc:
            print(f"Vision check failed: {exc}")
            return 1
        print("Synthetic vision check. Proposed actions:", [a.action for a in actions])
        return 0 if len(actions) == 1 and actions[0].action == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
