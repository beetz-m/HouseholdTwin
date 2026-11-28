"""
cram/avocado_perception.py on the test images: a whole fruit is a whole fruit; halves after the twist (seed in one,
a clean cavity in the other); a pitted fruit with seed coat left, read in the guided mode where the causal state
(seed out) settles seed against seed coat. The images are renders of the twin plus one photo (ILLUSTRATIVE thresholds).

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros tests/test_perception.py
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cram"))
sys.path.insert(0, str(ROOT))
pytest.importorskip("cv2")
import avocado_perception as AP  # noqa: E402

STRUCT = {"causal": {"belief": [dict(variable="length_L", mean=95.0, sd=4.0), dict(variable="diameter_D", mean=66.0, sd=3.0),
                                dict(variable="seed_length", mean=40.0, sd=2.5), dict(variable="ripeness_stage", mean=4.0, sd=0.5)],
                     "state": [dict(attribute="seed", value="out")]},
          "intention": {"goals": [dict(id="goal_seed_out", min=0.95, predicted=None)],
                        "risks": [dict(id="risk_testa_left", max=0.1, predicted=None)]}}


def img(rel):
    p = ROOT / rel
    if not p.exists():
        pytest.skip(f"{rel} missing (lab-data / renders)")
    return str(p)


def answers(res):
    return {a["key"]: a for a in res["answers"]}


def test_whole_photo():
    r = AP.perceive(img("inbox/avocado_on_burlap.jpg"), "image")
    assert r["view"] == "whole" and answers(r)["size"]["status"] == "PRIOR"


def test_halves_seed_in_one():
    r = AP.perceive(img("cram/avocado_knowrob/samples/render_halves.jpg"), "image")
    A = answers(r)
    assert r["view"] == "halves" and A["seed"]["answer"].startswith("in half 1") and "no seed-coat" in A["coat"]["answer"]


def test_pitted_guided_coat_left_and_plan():
    r = AP.perceive(img("cram/avocado_knowrob/samples/render_pitted_coat_left.jpg"), "guided", "spoon", STRUCT)
    A = answers(r)
    assert A["coat"]["answer"].startswith("yes") and A["seed"]["answer"].startswith("not in any half")
    assert [p["cue"] for p in r["plan"]] == ["seed", "coat", "rim", "browning"]
    assert any("settled by context" in s for s in r["simplifications"])


def test_free_questions():
    r = AP.perceive(img("cram/avocado_knowrob/samples/render_halves.jpg"), "image")
    assert "squeeze" in AP.ask("how firm is it?", r)["answer"]
    assert AP.ask("where is the pit?", r)["answer"].startswith("in half 1")
