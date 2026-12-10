"""Resample-move in the avocado belief (food/avocado_belief.py, 2026-12-10): after resampling, Metropolis moves under
the likelihood of the whole history keep the spread the evidence leaves (docs/OBSERVABILITY_MAP.md: the jitter-only
filter halved the spread of quantities no observation informs)."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_belief as AB  # noqa: E402
from food import avocado_materials as MAT  # noqa: E402
from food.end_effector import squeeze_reading  # noqa: E402


def readings(stage=2.4, U_f=1.1, seed=5):
    """A squeeze reading, a cut-force slope and another squeeze after a day, from one fixed fruit."""
    rng = np.random.default_rng(seed)
    k = float(np.interp(stage, AB.SQUEEZE_STAGE, AB.SQUEEZE_K))
    g = float(MAT.flesh_toughness(np.array([stage]))[0] * U_f)
    return [AB.Observation("squeeze", dict(k=squeeze_reading("probe", 4.0, k, rng), force_N=4.0, instrument="probe"), 0.0, "t"),
            AB.Observation("cut_force", dict(slope_N_per_m=g, se=0.015 * g), 0.0, "t"),
            AB.Observation("squeeze", dict(k=squeeze_reading("probe", 4.0, k, rng), force_N=4.0, instrument="probe"), 0.0, "t")]


def wsd(x, w):
    w = w / w.sum()
    m = (w * x).sum()
    return float(m), float(math.sqrt((w * (x - m) ** 2).sum()))


def test_uninformed_spread_is_kept():
    b = AB.AvocadoBelief.prior(n=2000, seed=1)
    _, sd0 = wsd(b.particles["ripening_rate"], b.weights)
    rng = np.random.default_rng(0)
    for _ in range(3):                                    # repeated evidence forces several resamplings
        for o in readings():
            b.observe(o, rng)
    assert len(b.move_accept) >= 2
    _, sd = wsd(b.particles["ripening_rate"], b.weights)
    assert sd > 0.85 * sd0, (sd, sd0)                   # jitter-only lost about half (0.52)
    _, sk = wsd(b.particles["skin_thickness"], b.weights)
    assert sk > 0.85 * 0.22 * 0.9                        # register sd 0.22 (truncated)


def test_agrees_with_exact_importance_weights():
    obs = readings()
    rng = np.random.default_rng(2)
    f = AB.AvocadoBelief.prior(n=3000, seed=2)
    for o in obs:
        f.observe(o, rng)
    e = AB.AvocadoBelief.prior(n=60000, seed=3)
    lw = np.zeros(e.n)
    for o in obs:
        lw += np.log(np.clip(e.likelihood(o, e.particles), 1e-300, None))
    w = np.exp(lw - lw.max())
    for k, log in (("ripeness_stage", False), ("flesh_strength_factor", True)):
        xf = np.log(f.particles[k]) if log else f.particles[k]
        xe = np.log(e.particles[k]) if log else e.particles[k]
        mf, sf = wsd(xf, f.weights)
        me, se = wsd(xe, w)
        assert abs(mf - me) < 0.25 * se + 0.02, (k, mf, me, se)
        assert 0.75 < sf / se < 1.33, (k, sf, se)


def test_ripeness_path_follows_the_wait(tmp_path):
    b = AB.AvocadoBelief.prior(n=1500, seed=4)
    rng = np.random.default_rng(4)
    o = readings()
    b.observe(o[0], rng)
    b.predict(48, rng)
    b.observe(o[2], rng)
    b.observe(o[1], rng)
    d_obs, d_now = b._days()
    assert b.stage_paths.shape == (b.n, 3)
    # the recorded stages and the current stage stay consistent with each candidate's rate (up to process noise)
    drift = b.particles["ripeness_stage"] - b.stage_paths[:, 0]
    assert np.median(np.abs(drift - b.particles["ripening_rate"] * 2.0)) < 0.2
    b.save(tmp_path / "b.npz")
    c = AB.AvocadoBelief.load(tmp_path / "b.npz")
    assert len(c.obs_log) == 3 and c.stage_paths.shape == b.stage_paths.shape
    c.move(np.random.default_rng(5), 1)                   # moves still work after loading
    assert np.isfinite(c.history_loglik(c.particles, c.stage_paths)[0]).all()
