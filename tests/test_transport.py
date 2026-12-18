"""Unit tests for background TransportAdapter, idle-yield guard, and AppNapGuard."""

from __future__ import annotations

from unittest.mock import MagicMock

from agent.transport import (
    AppNapGuard,
    Tier2PidTransport,
    Tier3IdleYieldTransport,
    select_best_transport,
)


def test_tier3_idle_yield_waits_for_user_idle():
    monitor = MagicMock()
    readings = iter([0.1, 0.2, 1.5])
    transport = Tier3IdleYieldTransport(
        monitor,
        idle_threshold_ms=1200,
        max_wait_ms=2000,
        idle_seconds_fn=lambda: next(readings, 1.5),
    )
    transport.click(100, 200)
    monitor.click_at.assert_called_once_with(100, 200, clicks=1)


def test_select_best_transport_respects_preferred_tier():
    monitor = MagicMock()
    t2 = select_best_transport(monitor, preferred_tier="tier_2_pid")
    assert isinstance(t2, Tier2PidTransport)
    assert t2.tier_name == "tier_2_pid"

    t3 = select_best_transport(monitor)
    assert isinstance(t3, Tier3IdleYieldTransport)
    assert t3.tier_name == "tier_3_idle_yield"


def test_app_nap_guard_context_manager():
    guard = AppNapGuard(pid=12345)
    with guard:
        pass
    assert guard._proc is None
