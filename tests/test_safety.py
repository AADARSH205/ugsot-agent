"""Unit tests for action parsing, safety guardrails, and emergency stop controls."""

import pytest

from agent.safety import (
    ActionParseError,
    AgentAction,
    EmergencyStopError,
    EmergencyStopMonitor,
    check_emergency_corner,
    evaluate_action_safety,
    parse_agent_action,
    parse_agent_actions,
)


def test_parse_valid_click_action_from_json_string() -> None:
    raw = """{
      "thought": "Click radio option B",
      "action": "click",
      "x": 1190,
      "y": 420,
      "dy": 0,
      "code": "",
      "key": "",
      "status": "Selecting option B"
    }"""
    act = parse_agent_action(raw)
    assert act.action == "click"
    assert act.x == 1190
    assert act.y == 420
    assert act.status == "Selecting option B"


def test_parse_fenced_json_and_float_coords() -> None:
    raw = """Here is the next action:
```json
{
  "thought": "Scroll down",
  "action": "scroll",
  "x": 640.4,
  "y": 500.6,
  "dy": -5,
  "code": null,
  "key": null,
  "status": "Scrolling"
}
```"""
    act = parse_agent_action(raw)
    assert act.action == "scroll"
    assert act.x == 640
    assert act.y == 501
    assert act.dy == -5
    assert act.code == ""
    assert act.key == ""


@pytest.mark.parametrize("key_name", ["return", "tab", "esc", "selectall", "backspace"])
def test_parse_valid_key_actions(key_name: str) -> None:
    act = parse_agent_action({"thought": "Send key", "action": "key", "key": key_name})
    assert act.action == "key"
    assert act.key == key_name


def test_parse_rejects_invalid_action() -> None:
    with pytest.raises(ActionParseError, match="Invalid action"):
        parse_agent_action({"thought": "Bad", "action": "rm_rf"})


def test_parse_rejects_invalid_key() -> None:
    with pytest.raises(ActionParseError, match="requires key"):
        parse_agent_action({"thought": "Bad key", "action": "key", "key": "f12"})


def test_parse_rejects_empty_paste_code() -> None:
    with pytest.raises(ActionParseError, match="non-empty 'code'"):
        parse_agent_action({"thought": "Paste", "action": "paste_code", "code": "   "})


def test_parse_rejects_malformed_json() -> None:
    with pytest.raises(ActionParseError, match="Invalid JSON"):
        parse_agent_action("{not valid json")


def test_parse_repairs_markdown_fenced_and_prose_wrapped_json() -> None:
    raw = (
        "Sure! Here is the next step:\n"
        "```json\n"
        '{"thought": "Click Next", "action": "click", "x": 1091, "y": 131, "status": "Next"}\n'
        "```\n"
        "Hope that helps!"
    )
    act = parse_agent_action(raw)
    assert act.action == "click"
    assert (act.x, act.y) == (1091, 131)


def test_parse_accepts_negative_multimonitor_coordinates() -> None:
    act = parse_agent_action({"thought": "Left display", "action": "click", "x": -640, "y": -120})
    assert (act.x, act.y) == (-640, -120)


def test_guardrail_blocks_auth_bypass_and_forces_ask_user() -> None:
    act = AgentAction(
        thought="Let's bypass login by injecting a session cookie",
        action="click",
        x=500,
        y=300,
    )
    decision = evaluate_action_safety(act, auto_submit=True)
    assert not decision.allowed
    assert decision.force_ask_user
    assert "bypass" in decision.reason.lower()


def test_guardrail_blocks_login_gate_and_requests_manual_signin() -> None:
    act = AgentAction(thought="Continue to portal", action="click", x=400, y=400)
    decision = evaluate_action_safety(act, page_text="Login required: enter your password")
    assert not decision.allowed
    assert decision.force_ask_user


def test_guardrail_blocks_finish_assessment_coordinates_by_default() -> None:
    act = AgentAction(
        thought="Assessment seems complete, clicking top bar button",
        action="click",
        x=1175,
        y=162,
        status="Clicking button",
    )
    decision = evaluate_action_safety(act, auto_submit=False)
    assert not decision.allowed
    assert decision.requires_confirmation
    assert "Finish assessment" in decision.reason


def test_guardrail_blocks_modal_confirm_finish_coordinates_by_default() -> None:
    act = AgentAction(
        thought="Confirming modal",
        action="click",
        x=825,
        y=505,
    )
    decision = evaluate_action_safety(act, auto_submit=False)
    assert not decision.allowed
    assert decision.requires_confirmation
    assert "Modal confirm Finish" in decision.reason


def test_guardrail_blocks_semantic_submit_all_by_default() -> None:
    act = AgentAction(
        thought="Click Submit all to finish the exam",
        action="click",
        x=300,
        y=300,
    )
    decision = evaluate_action_safety(act, auto_submit=False)
    assert not decision.allowed
    assert decision.requires_confirmation


def test_guardrail_allows_question_level_submit() -> None:
    act = AgentAction(
        thought="All test cases pass, clicking question-level Submit button",
        action="click",
        x=1085,
        y=220,
        status="Submitting current coding question",
    )
    decision = evaluate_action_safety(act, auto_submit=False)
    assert decision.allowed
    assert not decision.requires_confirmation


def test_guardrail_allows_next_question_even_if_thought_mentions_finish_assessment() -> None:
    act = AgentAction(
        thought="Click Next '>' button to the left of Finish assessment; stop before Finish assessment",
        action="click",
        x=1091,
        y=160,
        status="Next question >",
    )
    decision = evaluate_action_safety(act, auto_submit=False)
    assert decision.allowed
    assert not decision.requires_confirmation


def test_guardrail_blocks_window_local_finish_assessment_coords() -> None:
    act = AgentAction(
        thought="Clicking red button",
        action="click",
        x=1178,
        y=131,
        status="Red button",
    )
    decision = evaluate_action_safety(act, auto_submit=False)
    assert not decision.allowed
    assert decision.requires_confirmation


def test_guardrail_allows_finish_assessment_when_auto_submit_enabled() -> None:
    act = AgentAction(
        thought="Click Finish assessment",
        action="click",
        x=1175,
        y=162,
        status="Finish assessment",
    )
    decision = evaluate_action_safety(act, auto_submit=True)
    assert decision.allowed
    assert not decision.requires_confirmation


def test_emergency_corner_triggers_and_safe_positions_pass() -> None:
    check_emergency_corner((100.0, 200.0), corner_threshold=5.0)
    with pytest.raises(EmergencyStopError, match="top-left corner"):
        check_emergency_corner((2.0, 3.0), corner_threshold=5.0)


def test_emergency_stop_monitor_catches_foreground_drift_and_manual_trigger() -> None:
    monitor = EmergencyStopMonitor(corner_threshold=5.0)

    def bad_fg() -> None:
        raise RuntimeError("Foreground app changed to Safari")

    with pytest.raises(EmergencyStopError, match="Safari"):
        monitor.assert_safe(verify_foreground=bad_fg)
    assert monitor.triggered

    monitor2 = EmergencyStopMonitor()
    monitor2.trigger("Ctrl+C pressed")
    with pytest.raises(EmergencyStopError, match="Ctrl\\+C"):
        monitor2.assert_safe()


def test_parse_batched_actions_inherits_top_thought_and_wait_ms() -> None:
    payload = {
        "thought": "Paste solution and click Run",
        "status": "Coding batch",
        "actions": [
            {"action": "paste_code", "x": 700, "y": 350, "code": "print(1)", "wait_ms": 150},
            {"action": "click", "x": 1010, "y": 220, "wait_ms": 1400},
        ],
    }
    actions = parse_agent_actions(payload)
    assert len(actions) == 2
    assert actions[0].action == "paste_code"
    assert actions[0].wait_ms == 150
    assert actions[0].thought == "Paste solution and click Run"
    assert actions[1].action == "click"
    assert actions[1].x == 1010
    assert actions[1].wait_ms == 1400
