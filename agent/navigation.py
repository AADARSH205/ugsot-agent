"""Ground navigation in labels from this observation, never an earlier screen."""

from __future__ import annotations

import re
from typing import Any

from agent.safety import AgentAction


def opens_homework(action: AgentAction) -> bool:
    if action.action != "click":
        return False
    if re.fullmatch(r"homework(?: tab)?", action.status.strip(), re.I):
        return True
    return bool(
        re.search(
            r"\b(?:open|click|select|go to|navigate to|switch to)\s+(?:on\s+)?(?:the\s+)?['\"\x60]?homework\b",
            f"{action.status} {action.thought}",
            re.I,
        )
    )


def homework_heading(labels: list[dict[str, Any]]) -> bool:
    return any(
        str(item["text"]).strip().casefold() == "homework"
        and item["y_norm"] < 180
        and item["x_norm"] > 75
        for item in labels
    )


def score_homework_candidates(labels: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """Score and rank Homework sidebar candidates in the left navigation rail ROI."""
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in labels:
        text = str(item.get("text", "")).strip()
        lower = text.casefold()
        x_norm = float(item.get("x_norm", 9999))
        y_norm = float(item.get("y_norm", 0))
        if x_norm >= 280 or y_norm < 40:
            continue
        if "homework" not in lower:
            continue
        score = 0
        if lower == "homework":
            score += 100
        elif lower.startswith("homework"):
            score += 70
        else:
            score += 40
        if x_norm < 180 and y_norm >= 180:
            score += 30
        scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored


def check_homework_target(
    action: AgentAction, labels: list[dict[str, Any]], size: tuple[int, int] | None
) -> str:
    if not labels or not size:
        return ""
    if homework_heading(labels):
        return "Homework is already open. Do not click the sidebar again."
    scored = score_homework_candidates(labels)
    if not scored:
        return ""
    item = scored[0][1]
    if (
        abs(action.x * 1000 / size[0] - item["x_norm"]) > 50
        or abs(action.y * 1000 / size[1] - item["y_norm"]) > 30
    ):
        return "Proposed click misses the current Homework label."
    return ""
