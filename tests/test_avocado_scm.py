"""food/avocado_scm.py: the causal model reproduces the twin's coded laws at the prior medians, its likelihood is a
proper function of the observations, and learning moves toward the world's laws (small, fast versions of the
checks in scripts/avocado_scm_eval.py).

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros tests/test_avocado_scm.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_scm as M  # noqa: E402
from food import params as PR  # noqa: E402


@pytest.mark.parametrize("stage", [1.2, 2.0, 2.8, 3.6, 4.5])
def test_code_laws_are_hypothesis_B_at_the_medians(stage):
    """Since 2026-12-08 the twin's laws are hypothesis B (avocado_materials: interface softening, crack-path
    competition); until then they were A."""
    c = M.code_law_consistency(None, stage)
    for k in ("tau", "toughness", "shear", "p_clean", "p_clean_quarter"):
        assert c[k][0] == pytest.approx(c[k][1], rel=1e-9)
    assert c["peel"][0] == pytest.approx(c["peel"][1], rel=1e-9)


def test_likelihood_prefers_the_world_that_made_the_episode():
    rng = np.random.default_rng(3)
    th = {k: np.float64(v) for k, v in M.CODE_LAWS.items()}
    eps = [M.simulate(th, rng, M.geometry_of(PR.sample("avocado", i)), float(rng.uniform(1.5, 4.5)),
                      dict(T_max=0.3, F_spoon=10.0, F_cut=40.0)) for i in range(8)]
    code = M.Population(8, fixed=M.CODE_LAWS)
    off = M.Population(8, fixed=dict(M.CODE_LAWS, s_tau=M.CODE_LAWS["s_tau"] + 1.0))   # releases a stage later
    l_code = sum(np.log(M.episode_likelihood(code.th, e)[0]) for e in eps)
    l_off = sum(np.log(M.episode_likelihood(off.th, e)[0]) for e in eps)
    assert l_code > l_off


def test_epistemic_interval_shrinks_with_episodes():
    rng = np.random.default_rng(5)
    th = {k: np.float64(v) for k, v in M.CODE_LAWS.items()}
    pop = M.Population(600, seed=1)
    ref = M.simulate(th, rng, M.geometry_of(PR.sample("avocado", 4)), 3.0, dict(T_max=0.3, F_spoon=25, F_cut=40))
    w0 = M.predict_twist(pop, ref, 0.3)["torn"]
    for i in range(8):
        pop.update(M.simulate(th, rng, M.geometry_of(PR.sample("avocado", 100 + i)), float(rng.uniform(1.5, 4.5)),
                              dict(T_max=float(rng.uniform(0.05, 0.6)), F_spoon=10.0, F_cut=40.0)))
    w1 = M.predict_twist(pop, ref, 0.3)["torn"]
    assert (w1["hi"] - w1["lo"]) < (w0["hi"] - w0["lo"])


@pytest.mark.parametrize("token,args", [("TwistApart", dict(T_max_Nm=0.3)), ("RemoveSeed", dict(F_max_N=4.0)),
                                        ("LiftQuarter", dict(k=1, T_max_Nm=0.05)), ("CutRoundSeed", dict(F_max_N=12.0)),
                                        ("PeelSkin", dict(feedback=True)), ("SlicePiece", dict(n_slices=6, F_max_N=12.0))])
def test_belief_predictions_match_the_world(token, args):
    """With the world's laws known (a fixed population), the belief's predicted branch probabilities equal the
    world's outcome frequencies (two code paths over the same laws; 0.03 = discretisation of s and U)."""
    import collections
    from food import avocado_emulation as EM
    th = dict(M.CODE_LAWS)
    pop = M.Population(4, fixed=th)
    cnt, N = collections.Counter(), 1500
    for i in range(N):
        w = EM.HiddenFruit.draw(th, i, register_seed=4)
        cnt[w.step(token, args)[0]] += 1
    pred = EM.FruitBelief(pop, w.geom).predict(token, args)
    for b in set(cnt) | set(pred):
        assert pred.get(b, dict(p=0.0))["p"] == pytest.approx(cnt[b] / N, abs=0.03)


def test_pit_quarter_prediction_matches_the_world():
    import collections
    from food import avocado_emulation as EM
    th = dict(M.CODE_LAWS)
    pop = M.Population(4, fixed=th)
    cnt, N = collections.Counter(), 1500
    args = dict(k=4, F_max_N=1.5)
    for i in range(N):
        w = EM.HiddenFruit.draw(th, i, register_seed=4)
        cnt[w.step("PitQuarter", args)[0]] += 1
    pred = EM.FruitBelief(pop, w.geom).predict("PitQuarter", args)
    for b in set(cnt) | set(pred):
        assert pred.get(b, dict(p=0.0))["p"] == pytest.approx(cnt[b] / N, abs=0.03)
