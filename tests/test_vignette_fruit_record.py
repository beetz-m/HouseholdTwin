"""cram/vignette_bench.py vignette_fruit_record: a recorded scenario run keeps the benchmark's fruit record (hidden
truth, belief, route, account), so vignette_bench.score_fruit judges a recording like a benchmark episode; a failure
while building it is kept as an error and never loses the recording.

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros tests/test_vignette_fruit_record.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cram"))
import vignette_bench as VB  # noqa: E402


def test_the_record_names_the_lab_fruit_or_the_drawn_seed(monkeypatch):
    monkeypatch.setattr(VB, "fruit_record", lambda k, seed: {"seed": seed, "truth": {"stage": 3.0}})
    monkeypatch.delenv("AVOCADO_FRUIT_SEED", raising=False)
    monkeypatch.setenv("AVOCADO_FRUIT", "soft")
    assert VB.vignette_fruit_record(object()) == {"seed": None, "truth": {"stage": 3.0}, "fruit": "soft"}
    monkeypatch.setenv("AVOCADO_FRUIT_SEED", "1003")
    assert VB.vignette_fruit_record(object())["fruit"] == "seed 1003"


def test_a_failure_is_recorded_not_raised_and_the_scorer_skips_it(monkeypatch):
    def broken(k, seed):
        raise AttributeError("no twist monitor")
    monkeypatch.setattr(VB, "fruit_record", broken)
    rec = VB.vignette_fruit_record(object())
    assert rec == {"error": "AttributeError: no twist monitor"}
    assert VB.score_fruit(rec) == {}


def test_a_failed_scenario_is_marked_aborted(monkeypatch):
    monkeypatch.setattr(VB, "fruit_record", lambda k, seed: {"route": None, "truth": {"stage": 3.0}})
    monkeypatch.delenv("AVOCADO_FRUIT_SEED", raising=False)

    class K:
        lab_steps = [{"command": "detect", "status": "done"},
                     {"command": "vignette", "status": "failed: MotionMadeNoProgress: CartesianPose stopped approaching"}]
    rec = VB.vignette_fruit_record(K())
    assert rec["aborted"].startswith("failed: MotionMadeNoProgress")
    K.lab_steps = [{"command": "vignette", "status": "done: scenario"}]
    assert "aborted" not in VB.vignette_fruit_record(K())
