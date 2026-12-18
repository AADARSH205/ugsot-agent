from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from agent.homework import Homework, Observation, StudentScreen, Vision, main
from agent.safety import EmergencyStopError
from agent.screen import WindowInfo


def label(text, x=200, y=165):
    return dict(text=text, x_norm=x, y_norm=y)


def question(**changes):
    return Observation(
        page="question",
        title="History",
        number=1,
        total=2,
        saved_count=0,
        kind="single",
        answer="D",
        selected="",
        saved=False,
        confident=True,
        action="choose",
        target="Rewiring cables",
        x=260,
        y=675,
        code="",
    ).model_copy(update=changes)


def rows(o):
    return [
        label("Post-class assessment • History", 300, 103),
        label(f"Question {o.number} of {o.total}", 220, 257),
        label(f"{o.saved_count}/{o.total} QUIZ"),
        label("D Rewiring cables", 250, 676),
        label("1 Finish assessment", 921),
    ]


def decide(h, o, labels=None):
    return h.decide(o, rows(o) if labels is None else labels, (1280, 803), Path("fake.jpg"))


def saved(**updates):
    return question(
        saved=True, selected="D", saved_count=1, action="navigate", target="2", x=265, y=165
    ).model_copy(update=updates)


def test_queue_through_receipt():
    v = Mock(spec=Vision)
    h = Homework(Mock(), v, True)
    start = question(page="list", action="start", x=685, y=232)
    a = decide(h, start, [label("Homework", 119, 84), label("Start →", 685, 232)])
    assert (a.x, a.y) == (877, 186)
    assert decide(h, question()).status == "Select choice"
    v.inspect.return_value = saved()
    assert decide(h, saved()).status == "Next question"
    assert not h.complete()
    last = saved(number=2, saved_count=2, action="finish", x=921)
    v.inspect.return_value = last
    assert decide(h, last).status == "Finish assessment"
    confirm = question(page="confirm", action="confirm", x=500, y=600)
    modal = [label("History"), label("Finish", 500, 600)]
    with pytest.raises(EmergencyStopError):
        decide(h, confirm, modal + [label("1 unanswered")])
    assert decide(h, confirm, modal).status == "Confirm Finish assessment"
    assert h.completed == 0
    receipt = question(page="result", action="homework", x=60, y=400)
    assert (
        decide(h, receipt, [label("History submitted"), label("Homework", 60, 400)]).status
        == "Open Homework"
    )
    assert h.completed == 1 and not h.verified and not h.title
    assert (
        decide(
            h,
            question(page="list", action="done"),
            [label("Homework", 119, 84), label("0 to submit")],
        ).action
        == "done"
    )


@pytest.mark.parametrize(
    "bad",
    [
        saved(selected="B"),
        saved(saved=False),
        saved(title="Other"),
        saved(saved_count=0),
        saved(number=2),
        saved(answer="B", selected="B"),
    ],
)
def test_unverified_save(bad):
    h = Homework(Mock(), Mock(), True)
    decide(h, question())
    with pytest.raises(EmergencyStopError):
        decide(h, bad)
    assert not h.verified


@pytest.mark.parametrize("submit,disagree", [(False, False), (True, True)])
def test_finish_requires_permission_and_agreement(submit, disagree):
    vision = Mock(spec=Vision)
    h = Homework(Mock(), vision, submit)
    last = saved(total=1, action="finish", x=921)
    vision.inspect.return_value = last.model_copy(update={"confident": not disagree})
    with pytest.raises(EmergencyStopError):
        decide(h, last)
    assert not h.finishing


def test_window_changed(tmp_path):
    s = StudentScreen(runs_dir=tmp_path)
    s.window = WindowInfo(1, 0, 0, 1280, 803)
    s.observed = tmp_path / "old.jpg"
    with (
        patch.object(s, "ensure_safe_to_act"),
        patch.object(s, "get_window_info", return_value=WindowInfo(2, 0, 0, 1280, 803)),
        pytest.raises(EmergencyStopError),
    ):
        s.check_point(200, 300)


def test_flags():
    with pytest.raises(SystemExit) as exc:
        main(["--auto-submit"])
    assert exc.value.code == 2


def test_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    img = tmp_path / "screen.jpg"
    Image.new("RGB", (1280, 803)).save(img)
    with patch("agent.homework.StudentScreen") as cls, patch("agent.homework.Vision") as vision:
        screen = cls.return_value.__enter__.return_value
        screen.corner_threshold = 5
        screen.capture_screenshot.return_value = img
        screen.last_capture_offset = (0, 0)
        screen.last_capture_logical_size = (1280, 803)
        screen.extract_ocr_labels.return_value = rows(question())
        vision.return_value.inspect.return_value = question()
        assert main([]) == 0
        screen.click.assert_not_called()
        screen.paste_code.assert_not_called()
        screen.ensure_accessibility.assert_not_called()
