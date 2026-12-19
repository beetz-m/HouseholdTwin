"""cram/outcome_record.py and its use by the hidden true avocado: every outcome computed on the TRUE fruit is kept
with the model's own quantities and the model's module and version, for the recording's scene.json
"processOutcomes" (CRAMERA2 episode explanations, approved 2026-12-19).

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros tests/test_outcome_record.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cram"))
sys.path.insert(0, str(ROOT))
from outcome_record import OutcomeLog, model_version  # noqa: E402
from food import avocado_process as PRC  # noqa: E402
from food.avocado import Avocado  # noqa: E402


def test_an_outcome_is_kept_with_the_models_quantities_and_version_and_is_json_safe():
    avo = Avocado(0)
    stage = float(avo.p["ripeness_stage"])
    rng = np.random.default_rng(2)
    log = OutcomeLog()
    plane = PRC.CutPlane(0.0, 360.0)
    out = log.add(PRC.twist_apart(avo, plane, rng, stage, 360.0, 1.5), "food/avocado_process.py", stage, T_max_Nm=1.5)
    assert out.action == "twist_apart"                       # returned unchanged
    e = json.loads(json.dumps(log.to_json()))[0]
    assert e["action"] == "twist_apart" and e["outcome"] == out.outcome and e["T_max_Nm"] == 1.5
    assert {"T_needed_Nm", "T_bridge_Nm", "p_clean", "interface"} <= set(e["truth"])
    assert e["stage"] == pytest.approx(stage) and e["seq"] == 0 and e["t"] > 0
    assert e["model"]["module"] == "food/avocado_process.py" and e["model"]["commit"]


def test_a_dict_outcome_needs_its_action_named():
    log = OutcomeLog()
    log.add(dict(ok=False, outcome="bruised", truth=dict(grip_N=np.float64(30.0))), "food/end_effector.py", 3.0,
            action="grip")
    e = log.to_json()[0]
    assert e["action"] == "grip" and e["truth"] == {"grip_N": 30.0} and e["measured"] == {}


def test_model_version_reports_uncommitted_changes():
    v = model_version("cram/outcome_record.py")
    assert v["module"] == "cram/outcome_record.py" and isinstance(v["uncommitted"], bool)


def test_the_true_avocado_records_what_it_executes():
    pytest.importorskip("coraplex")
    import avocado_pr2_demo as D
    t = D.TrueAvocado(D.INSTANCE)
    cut = t.cut_round_seed()
    t.twist_apart() if cut.ok else None
    t.squeeze(3.0)
    acts = [e["action"] for e in t.log.to_json()]
    assert acts[0] == "cut_round_seed" and acts[-1] == "squeeze"
    assert all(e["model"]["module"].startswith("food/") for e in t.log.to_json())
