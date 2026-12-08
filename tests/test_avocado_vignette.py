"""food/avocado_vignette.py: trends of the vignette's process laws (quartering, lifting quarters, slicing, peeling with
feedback) on avocado_4, built the way cram/avocado_pr2_demo.py TrueAvocado builds it. The laws are ILLUSTRATIVE;
these tests check their qualitative behaviour and determinism, not numbers.

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros tests/test_avocado_vignette.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_process as PRC  # noqa: E402
from food import avocado_vignette as V  # noqa: E402
from food.avocado import Avocado as AvocadoModel  # noqa: E402

INSTANCE = ROOT / "assets" / "food" / "avocado_4"
SEEDS = range(60)


@pytest.fixture(scope="module")
def fruit():
    rec = json.load(open(INSTANCE / "instance.json"))
    hp = {k: v for k, v in rec["hidden_params"].items() if not k.startswith("_")}   # as TrueAvocado
    avo = AvocadoModel(rec.get("seed", 0), overrides=hp)
    plane = PRC.CutPlane(rec["cuts"]["half_a"]["plane_azimuth_deg"], 360.0)
    return avo, plane, float(hp["ripeness_stage"])


def mean_peel(avo, plane, stage, key, feedback=False, piece="quarter"):
    return float(np.mean([V.peel_skin(avo, np.random.default_rng(s), stage, piece, feedback, plane=plane).truth[key]
                          for s in SEEDS]))


def test_params_table():
    for k, (val, unit, status, note) in V.VIGNETTE_PARAMS.items():
        assert status in ("ILLUSTRATIVE", "DERIVED"), k
        assert note, k


def test_quarter_cut_is_perpendicular_and_full(fruit):
    avo, plane, stage = fruit
    out = V.quarter_cut(avo, plane, np.random.default_rng(0), stage)
    assert out.outcome == "quartered" and out.ok
    assert abs(out.truth["plane_azimuth_deg"] - plane.azimuth_deg - 90.0) < 1e-9
    part = V.quarter_cut(avo, PRC.CutPlane(plane.azimuth_deg, 200.0), np.random.default_rng(0), stage)
    assert part.outcome == "partly_quartered" and not part.ok


def test_quarter_volumes_add_up(fruit):
    avo, plane, _ = fruit
    q = [V.piece_flesh_ml(avo, plane, "quarter", k) for k in range(4)]
    assert abs(sum(q) - V.piece_flesh_ml(avo, plane, "whole")) < 0.5
    assert min(q) > 0.15 * sum(q)


@pytest.mark.parametrize("stage", [1.5, 2.5, 3.0, 4.0, 5.0])
def test_quarter_needs_less_torque_than_twist(fruit, stage):
    avo, plane, _ = fruit
    for s in SEEDS:
        tw = PRC.twist_apart(avo, plane, np.random.default_rng(s), stage, 360.0, T_max=10.0)
        q = V.pull_quarter(avo, np.random.default_rng(s), stage, 0, T_max=10.0, F_max=1e3)
        assert q.truth["T_needed_Nm"] < tw.truth["T_needed_Nm"]
        assert q.truth["T_needed_Nm"] == pytest.approx(0.25 * q.truth["T_twist_interface_Nm"])


def test_quarter_tears_less_unripe_and_seed_stays_on_last(fruit):
    avo, plane, _ = fruit
    # since 2026-12-08 (phase A) the outcome is the fruit's crack path (its own strength factors), not a draw: vary the
    # fruit, not the stream; limits lifted, since an unripe quarter now stalls at the default 1 N m (the flesh's
    # strength sets the torque) instead of tearing
    from food.params import sample

    def torn(st):
        out = []
        for sd in range(40):
            hp = {k: v for k, v in sample("avocado", 7000 + sd).items() if not k.startswith("_")}
            a = AvocadoModel(7000 + sd, overrides=dict(hp, ripeness_stage=st))
            out.append(V.pull_quarter(a, np.random.default_rng(sd), st, 0, T_max=1e9, F_max=1e9).outcome == "torn")
        return np.mean(out)
    assert torn(1.5) > torn(4.0)
    last = V.pull_quarter(avo, np.random.default_rng(0), 3.0, 2, removed=(0, 1, 3))
    assert last.outcome == "seed_in_quarter"
    mid = V.pull_quarter(avo, np.random.default_rng(0), 3.0, 1, removed=(0,))
    assert mid.measured["seed_held_by"] == [2, 3]


def test_partial_quarter_cut_bridge_adds_torque(fruit):
    avo, plane, stage = fruit
    T = [V.quarter_bridge_torque(avo, plane, stage, (360.0, 200.0), k) for k in range(4)]
    assert max(T) > 0 and V.quarter_bridge_torque(avo, plane, stage, (360.0, 360.0), 0) == 0.0


def test_slicing_mashes_when_soft(fruit):
    avo, plane, _ = fruit
    mashed = lambda st: np.mean([np.mean(V.slice_piece(avo, np.random.default_rng(s), st, "half", 4,  # noqa: E731
                                                       plane=plane).truth["mashed"]) for s in SEEDS])
    assert mashed(3.0) < 0.05 < 0.5 < mashed(5.0)
    out = V.slice_piece(avo, np.random.default_rng(0), 3.0, "half", 4, plane=plane)
    assert out.outcome == "sliced" and len(out.measured["slice_thickness_mm"]) == 4
    assert out.measured["mean_thickness_mm"] == pytest.approx(avo.D / 4 * 1e3, rel=0.15)   # 2R / 4 slices


def test_torn_half_loses_its_chunks_only(fruit):
    avo, plane, _ = fruit
    chunks = [dict(psi_deg=0.0, lat_deg=0.0, radii_mm=[8.0, 6.0, 3.0])]
    out = V.slice_piece(avo, np.random.default_rng(0), 3.0, "torn_half", 4, torn_chunks=chunks, plane=plane)
    assert out.truth["flesh_lost_prior_ml"] > 0 and out.truth["flesh_lost_ml"] == 0.0
    assert sum(out.truth["slice_flesh_ml"]) == pytest.approx(out.truth["piece_flesh_ml"] -
                                                             out.truth["flesh_lost_prior_ml"], abs=0.05)


def test_slicing_stalls_at_force_limit(fruit):
    avo, plane, _ = fruit
    # 1.5 N: below the stroke forces of an unripe half (2-2.9 N) (flesh toughness 120 J/m2, ANALOGUE since 2026-12-04; 5 N was
    # enough to stall with the earlier ILLUSTRATIVE 300 J/m2)
    out = V.slice_piece(avo, np.random.default_rng(0), 1.0, "half", 4, F_max=1.5, plane=plane)
    assert out.outcome == "stalled" and not out.ok


def test_peel_cleaner_ripe_than_unripe(fruit):
    avo, plane, _ = fruit
    assert mean_peel(avo, plane, 4.0, "skin_left_mm2") < 0.1 * mean_peel(avo, plane, 1.5, "skin_left_mm2")
    ok = lambda st: np.mean([V.peel_skin(avo, np.random.default_rng(s), st, "quarter", plane=plane).ok  # noqa: E731
                             for s in SEEDS])
    assert ok(4.0) > ok(1.5) and ok(4.0) > ok(5.0)


def test_overripe_tears(fruit):
    avo, plane, _ = fruit
    assert mean_peel(avo, plane, 5.0, "flesh_lost_ml") > 3 * mean_peel(avo, plane, 4.0, "flesh_lost_ml")
    assert V.p_flesh_away(5.0) > V.p_flesh_away(4.0) > 0 and V.p_strip_break(1.5) > V.p_strip_break(4.0)


@pytest.mark.parametrize("stage", [4.7, 5.0])
def test_feedback_reduces_flesh_loss(fruit, stage):
    avo, plane, _ = fruit
    fixed = mean_peel(avo, plane, stage, "flesh_lost_ml", feedback=False)
    fb = mean_peel(avo, plane, stage, "flesh_lost_ml", feedback=True)
    assert fb < 0.7 * fixed
    o = V.peel_skin(avo, np.random.default_rng(3), stage, "quarter", True, plane=plane)
    assert len(o.measured["flesh_on_skin"]) == V.P("peel_segments")
    assert o.measured["n_switches"] <= 2


def test_deterministic(fruit):
    avo, plane, stage = fruit
    for f in (lambda r: V.quarter_cut(avo, plane, r, stage),
              lambda r: V.pull_quarter(avo, r, 1.8, 0, plane=plane),
              lambda r: V.slice_piece(avo, r, 4.8, "quarter", 3, plane=plane, k=2),
              lambda r: V.peel_skin(avo, r, 4.9, "quarter", True, plane=plane)):
        assert f(np.random.default_rng(7)).as_dict() == f(np.random.default_rng(7)).as_dict()
