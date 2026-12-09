"""cram/avocado_sdt_view.py: the lab's SDT tab computes from the same law functions as the twin, and a what-if never
changes the register or the fruit. Uses the preview's stand-in kitchen (a real SDT node, a register fruit as truth).

    PYTHONPATH=.:cram ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros \
        tests/test_sdt_view.py
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cram"))
import avocado_sdt_view as SV  # noqa: E402
import sdt_view_preview as PV  # noqa: E402
from food import avocado_materials as MAT  # noqa: E402
from food import avocado_process as PRC  # noqa: E402
from food import params as PR  # noqa: E402


@pytest.fixture(scope="module")
def k():
    return PV.stand_in(1006)


def test_snapshot_matches_the_twins_laws(k):
    s = SV.snapshot(k)
    f = s["fruit"]
    o = PRC.twist_apart(k.truth.avo, PRC.CutPlane(0, 360), __import__("numpy").random.default_rng(0), k.truth.stage,
                        360.0, T_max=f["twist_limit_Nm"])
    assert f["twist"]["T_needed_Nm"] == pytest.approx(o.truth["T_needed_Nm"], rel=1e-9)
    assert f["twist"]["outcome"] == {"halved": "clean", "halved_torn": "torn", "stuck": "stuck"}[o.outcome]
    assert s["curves"]["p_clean_twist"][s["curves"]["stage"].index(4.0)] == pytest.approx(float(MAT.p_clean(4.0)))
    r = s["robot"]
    assert r["p_clean"] + r["p_torn"] + r["p_stuck"] == pytest.approx(1.0)


def test_whatif_moves_the_answer_not_the_register(k):
    before = PR.AVOCADO["flesh_shear_ratio"]
    w = SV.whatif(k, dict(consts={"flesh_shear_ratio": 0.04}, twist_limit=0.99))
    assert PR.AVOCADO["flesh_shear_ratio"] == before and MAT.value("flesh_shear_ratio") == before[1]
    base = SV.whatif(k, dict(twist_limit=0.99))
    assert w["fruit"]["twist"]["T_needed_Nm"] <= base["fruit"]["twist"]["T_needed_Nm"]
    assert w["robot"]["p_stuck"] < base["robot"]["p_stuck"]
