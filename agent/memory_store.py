"""Dual-layer persistent Self-Learning Memory (Layer A SiteProfile + Layer B ReflexionRules)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MEMORY_PATH = Path.home() / ".agent_memory" / "ui_memory.json"


@dataclass
class SiteProfile:
    """Layer A: deterministic site/app behavioral parameters."""

    app_scope: str
    layout_shift_detected: bool = False
    post_click_settle_ms: int = 450
    hover_tooltip_detected: bool = True
    coordinate_offset_bias: dict[str, int] = field(default_factory=lambda: {"dx": 0, "dy": 0})
    batching_safe: bool = True
    batch_attempts: int = 0
    batch_successes: int = 0


@dataclass
class ReflexionRule:
    """Layer B: distilled episodic reflexion rule injected into the system prompt."""

    id: str
    app_scope: str
    trigger: str
    mistake_to_avoid: str
    correct_behavior: str
    confidence: float = 0.7
    times_prevented: int = 0
    last_used: float = field(default_factory=time.time)


class DualLayerMemoryStore:
    """Persistent JSON dual-layer memory store keyed by `app_scope`."""

    def __init__(self, store_path: Path = DEFAULT_MEMORY_PATH) -> None:
        self.store_path = Path(store_path)
        self.profiles: dict[str, SiteProfile] = {}
        self.rules: dict[str, ReflexionRule] = {}
        self.load()

    def load(self) -> None:
        try:
            if not self.store_path.exists():
                return
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            for scope, p_data in raw.get("profiles", {}).items():
                if isinstance(p_data, dict):
                    self.profiles[scope] = SiteProfile(**p_data)
            for rid, r_data in raw.get("rules", {}).items():
                if isinstance(r_data, dict):
                    self.rules[rid] = ReflexionRule(**r_data)
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "profiles": {k: asdict(v) for k, v in self.profiles.items()},
                "rules": {k: asdict(v) for k, v in self.rules.items()},
            }
            self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_profile(self, app_scope: str) -> SiteProfile:
        if app_scope not in self.profiles:
            self.profiles[app_scope] = SiteProfile(app_scope=app_scope)
        return self.profiles[app_scope]

    def record_layout_shift(self, app_scope: str, measured_shift_ms: float) -> SiteProfile:
        """Layer A auto-tuning: bump `post_click_settle_ms` = measured_duration + 300ms."""
        profile = self.get_profile(app_scope)
        if measured_shift_ms > 50.0:
            profile.layout_shift_detected = True
            target_ms = min(2500, max(profile.post_click_settle_ms, int(measured_shift_ms) + 300))
            profile.post_click_settle_ms = target_ms
            self.save()
        return profile

    def record_batch_outcome(self, app_scope: str, succeeded: bool) -> SiteProfile:
        """Track batch success rate; disable `batching_safe` if < 80% over >= 5 batches."""
        profile = self.get_profile(app_scope)
        profile.batch_attempts += 1
        if succeeded:
            profile.batch_successes += 1
        if profile.batch_attempts >= 5:
            profile.batching_safe = (profile.batch_successes / profile.batch_attempts) >= 0.80
        self.save()
        return profile

    def record_failure_episode(
        self,
        *,
        app_scope: str,
        failure_type: str,
        trigger: str,
        mistake_to_avoid: str,
        correct_behavior: str,
    ) -> ReflexionRule:
        """Distill and deduplicate a Layer B rule from a failure episode."""
        key_src = f"{app_scope}:{failure_type}:{trigger.lower().strip()}"
        rule_id = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:10]
        now = time.time()
        if rule_id in self.rules:
            rule = self.rules[rule_id]
            rule.confidence = min(1.0, rule.confidence + 0.1)
            rule.last_used = now
            rule.correct_behavior = correct_behavior
        else:
            rule = ReflexionRule(
                id=rule_id,
                app_scope=app_scope,
                trigger=trigger,
                mistake_to_avoid=mistake_to_avoid,
                correct_behavior=correct_behavior,
                confidence=0.75,
                times_prevented=0,
                last_used=now,
            )
            self.rules[rule_id] = rule
        self._prune_rules()
        self.save()
        return rule

    def get_top_rules(self, app_scope: str, *, limit: int = 4) -> list[ReflexionRule]:
        matching = [
            r
            for r in self.rules.values()
            if r.app_scope == app_scope and r.confidence >= 0.25
        ]
        matching.sort(key=lambda r: (r.confidence, r.times_prevented, r.last_used), reverse=True)
        return matching[:limit]

    def format_rules_block(self, app_scope: str, *, limit: int = 4) -> tuple[str, list[str]]:
        top = self.get_top_rules(app_scope, limit=limit)
        if not top:
            return ("", [])
        lines = ["## Learned Site Rules"]
        ids: list[str] = []
        for r in top:
            lines.append(f"- [{r.trigger}] Avoid: {r.mistake_to_avoid}. Do: {r.correct_behavior}")
            ids.append(r.id)
        return ("\n".join(lines), ids)

    def reinforce_rules(self, rule_ids: list[str], *, succeeded: bool) -> None:
        if not rule_ids:
            return
        now = time.time()
        for rid in rule_ids:
            rule = self.rules.get(rid)
            if rule is None:
                continue
            rule.last_used = now
            if succeeded:
                rule.confidence = min(1.0, rule.confidence + 0.05)
                rule.times_prevented += 1
            else:
                rule.confidence = max(0.0, rule.confidence - 0.2)
        self._prune_rules()
        self.save()

    def _prune_rules(self, *, max_rules: int = 40) -> None:
        to_delete = [rid for rid, r in self.rules.items() if r.confidence < 0.15]
        for rid in to_delete:
            del self.rules[rid]
        if len(self.rules) > max_rules:
            ordered = sorted(
                self.rules.values(),
                key=lambda r: (r.confidence, r.times_prevented, r.last_used),
            )
            for r in ordered[: len(self.rules) - max_rules]:
                self.rules.pop(r.id, None)
