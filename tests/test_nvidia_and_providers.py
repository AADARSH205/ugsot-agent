"""Unit tests for NVIDIA NIM client, Vision/Web planners, and provider selection."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import runner as desktop_runner
from agent import web_runner
from agent.nvidia_client import (
    DEFAULT_NVIDIA_MODEL,
    NvidiaAPIError,
    NvidiaChatClient,
    RateLimiter,
)


class FakeSession:
    def __init__(self, responses: list[tuple]) -> None:
        self._responses = list(responses)
        self.requests: list[tuple[str, dict]] = []

    def post(self, url: str, json: dict, timeout: float = 60.0):  # noqa: A002
        self.requests.append((url, json))
        item = self._responses.pop(0)
        status, body = item[0], item[1]
        headers = item[2] if len(item) > 2 else {}
        return SimpleNamespace(
            status_code=status,
            text=globals()["json"].dumps(body),
            headers=headers,
            json=lambda: body,
        )


def test_nvidia_client_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        NvidiaChatClient()


def test_nvidia_client_retries_without_response_format_on_400() -> None:
    session = FakeSession(
        [
            (400, {"error": {"message": "response_format is not supported by this model"}}),
            (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"thought":"ok","actions":[{"action":"done","status":"hi"}]}'
                            }
                        }
                    ]
                },
            ),
        ]
    )
    client = NvidiaChatClient(api_key="nvapi-test", session=session)
    out = client.complete([{"role": "user", "content": "hi"}])

    assert '"done"' in out
    assert len(session.requests) == 2
    assert "response_format" in session.requests[0][1]
    assert "response_format" not in session.requests[1][1]


def test_nvidia_client_raises_on_http_error() -> None:
    session = FakeSession([(401, {"error": {"message": "Invalid API key"}})])
    client = NvidiaChatClient(api_key="nvapi-bad", session=session)
    with pytest.raises(NvidiaAPIError, match="HTTP 401"):
        client.complete([{"role": "user", "content": "hi"}])


def test_nvidia_vision_planner_sends_base64_image_and_parses_batch(tmp_path: Path) -> None:
    import struct

    shot = tmp_path / "step_001.jpg"
    sof0 = b"\xff\xc0" + struct.pack(">HBHH", 11, 8, 800, 1280) + b"\x03\x01\x11\x00"
    shot.write_bytes(b"\xff\xd8" + sof0 + b"\xff\xd9")
    session = FakeSession(
        [
            (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "thought": "Paste and Run",
                                        "actions": [
                                            {
                                                "action": "paste_code",
                                                "x": 500,
                                                "y": 400,
                                                "code": "print(1)",
                                            },
                                            {
                                                "action": "click",
                                                "x": 800,
                                                "y": 250,
                                                "wait_ms": 1400,
                                            },
                                        ],
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        ]
    )
    client = NvidiaChatClient(api_key="nvapi-test", session=session)
    planner = desktop_runner.NvidiaVisionPlanner(client=client)
    actions = planner.next_actions(
        goal="Solve",
        screenshot_path=shot,
        playbook_text="Playbook",
        history=[],
        step_index=1,
    )

    assert len(actions) == 2
    assert actions[0].action == "paste_code"
    assert (actions[0].x, actions[0].y) == (640, 320)
    assert actions[1].action == "click"
    assert (actions[1].x, actions[1].y) == (1024, 200)
    sent_payload = session.requests[0][1]
    assert sent_payload["model"] == DEFAULT_NVIDIA_MODEL
    assert sent_payload["temperature"] == 0.0
    assert sent_payload["chat_template_kwargs"] == {"enable_thinking": False}
    user_parts = sent_payload["messages"][1]["content"]
    assert user_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_nvidia_web_planner_parses_batch() -> None:
    session = FakeSession(
        [
            (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "thought": "Select option",
                                        "actions": [
                                            {"action": "select_radio", "target": "Option A"},
                                            {"action": "done", "status": "Done"},
                                        ],
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        ]
    )
    client = NvidiaChatClient(api_key="nvapi-test", session=session)
    planner = web_runner.NvidiaWebPlanner(client=client)
    actions = planner.next_actions(
        goal="Answer MCQ",
        dom_state={"title": "Quiz", "bodyText": "Q1"},
        history=[],
        step_index=1,
    )
    assert [a.action for a in actions] == ["select_radio", "done"]


def test_runner_defaults_to_nvidia_provider(monkeypatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.delenv("UGS_PROVIDER", raising=False)

    d_runner = desktop_runner.DesktopAgentRunner(desktop_runner.DesktopRunnerConfig(goal="Test"))
    assert isinstance(d_runner._get_planner(), desktop_runner.NvidiaVisionPlanner)

    w_runner = web_runner.WebAgentRunner(web_runner.WebRunnerConfig(goal="Test"))
    assert isinstance(w_runner._get_planner(), web_runner.NvidiaWebPlanner)


def test_rate_limiter_paces_calls_above_rpm_threshold() -> None:
    now = [10.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    limiter = RateLimiter(rpm=30.0, clock=fake_clock, sleep_fn=fake_sleep)
    assert limiter.acquire() == 0.0
    now[0] += 0.5
    waited = limiter.acquire()
    assert waited == pytest.approx(1.5)
    assert sleeps == [pytest.approx(1.5)]


def test_nvidia_client_retries_429_with_retry_after() -> None:
    sleeps: list[float] = []
    session = FakeSession(
        [
            (429, {"error": {"message": "Rate limited"}}, {"Retry-After": "1.25"}),
            (
                200,
                {
                    "choices": [
                        {"message": {"content": '{"thought":"ok","actions":[{"action":"done"}]}'}}
                    ]
                },
            ),
        ]
    )
    client = NvidiaChatClient(
        api_key="nvapi-test",
        rpm=0,
        session=session,
        sleep_fn=sleeps.append,
    )
    out = client.complete([{"role": "user", "content": "hi"}])
    assert '"done"' in out
    assert sleeps == [1.25]


def test_nvidia_vision_planner_escalates_on_stall_alert(tmp_path: Path) -> None:
    import struct

    shot = tmp_path / "step_002.jpg"
    sof0 = b"\xff\xc0" + struct.pack(">HBHH", 11, 8, 800, 1280) + b"\x03\x01\x11\x00"
    shot.write_bytes(b"\xff\xd8" + sof0 + b"\xff\xd9")

    session = FakeSession(
        [
            (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"thought":"Retry","actions":[{"action":"done"}]}'
                            }
                        }
                    ]
                },
            ),
        ]
    )
    client = NvidiaChatClient(api_key="nvapi-test", rpm=0, session=session)
    planner = desktop_runner.NvidiaVisionPlanner(
        client=client,
        reasoning_model="nvidia/stronger-vl",
    )
    planner.next_actions(
        goal="Solve",
        screenshot_path=shot,
        playbook_text="",
        history=[{"step": 1, "action": "stall_alert", "status": "Repeated click"}],
        step_index=2,
    )
    sent = session.requests[0][1]
    assert sent["model"] == "nvidia/stronger-vl"
    assert "chat_template_kwargs" not in sent


def test_zero_retries_means_no_rate_limit_retry():
    session = FakeSession([(429, {"error": "busy"})])
    client = NvidiaChatClient(api_key="test", session=session, rpm=0, max_429_retries=0)
    with pytest.raises(NvidiaAPIError, match="429"):
        client.complete([])
    assert len(session.requests) == 1


def test_server_failure_keeps_fallback_for_empty_reply_retry():
    from agent.nvidia_client import DEFAULT_NVIDIA_BASE_URL, FALLBACK_VISION_MODELS

    session = FakeSession(
        [
            (503, {}),
            (503, {}),
            (200, {"choices": [{"message": {"content": ""}}]}),
            (200, {"choices": [{"message": {"content": "OK"}}]}),
        ]
    )
    client = NvidiaChatClient(
        api_key="test",
        base_url=DEFAULT_NVIDIA_BASE_URL,
        model=DEFAULT_NVIDIA_MODEL,
        session=session,
        rpm=0,
        max_429_retries=1,
        sleep_fn=lambda _: None,
    )
    assert client.complete([]) == "OK"
    assert [r[1]["model"] for r in session.requests] == [DEFAULT_NVIDIA_MODEL] * 2 + [
        FALLBACK_VISION_MODELS[0]
    ] * 2


def test_empty_after_retry_raises():
    empty = (200, {"choices": [{"message": {"content": ""}}]})
    client = NvidiaChatClient(api_key="test", session=FakeSession([empty, empty]), rpm=0)
    with pytest.raises(NvidiaAPIError, match="No usable completion"):
        client.complete([])


def test_screening_outage_stops_before_fallback():
    unavailable = (503, {"detail": "content safety screening is temporarily unavailable"})
    session = FakeSession([unavailable, unavailable])
    client = NvidiaChatClient(
        api_key="test", session=session, rpm=0, max_429_retries=1, sleep_fn=lambda _: None
    )
    with pytest.raises(NvidiaAPIError, match="screening"):
        client.complete([])
    assert len(session.requests) == 2


def test_provider_failure_stops_desktop_without_input(tmp_path):
    from tests.test_cli_and_runners import FakeScreen

    screen = FakeScreen(tmp_path)

    class Offline:
        def next_action(self, **kwargs):
            raise NvidiaAPIError("HTTP 503")

    result = desktop_runner.DesktopAgentRunner(
        desktop_runner.DesktopRunnerConfig(goal="inspect"),
        screen=screen,  # type: ignore[arg-type]
        planner=Offline(),
    ).run()
    assert result.status == "provider_error"
    assert not screen.actions
