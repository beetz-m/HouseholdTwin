"""food/avocado_materials.py (phase A, docs/SIM_FRAMEWORK_PLAN.md): one place for the material functions; seed
release as a crack-path competition. Fast checks; the full qualitative exit test is tools/matA_checks.py.

    PYTHONPATH=. ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros \
        tests/test_avocado_materials.py
"""
import numpy as np
import pytest

from food import avocado_materials as MAT
from food import avocado_process as PRC
from food import avocado_vignette as V
from food.avocado import Avocado
from food.params import sample


def _fruit(seed, stage, **over):
    hp = {k: v for k, v in sample("avocado", seed).items() if not k.startswith("_")}
    hp.update(over, ripeness_stage=stage)
    return Avocado(seed, overrides=hp)


def test_interface_softens_faster_than_the_flesh():
    """The ordering the release needs: the interface is stronger than the flesh when unripe, weaker when ripe."""
    assert MAT.interface_strength(1.5) > MAT.flesh_shear_strength(1.5)
    assert MAT.interface_strength(4.0) < MAT.flesh_shear_strength(4.0)
    s = np.linspace(1.5, 4.0, 26)
    r = MAT.interface_strength(s) / MAT.flesh_shear_strength(s)
    assert r[-1] < r[0]


def test_derived_p_clean_limits_and_quarter_order():
    assert MAT.p_clean(1.5) < 0.1 and MAT.p_clean(4.0) > 0.9
    s = np.linspace(1.0, 5.0, 81)
    assert np.all(MAT.p_clean(s, "peel_front") >= MAT.p_clean(s, "twist"))


def test_outcome_follows_the_factors_not_a_draw():
    """Same fruit, different random streams: the same crack path (no independent clean/torn draw)."""
    a = _fruit(5003, 2.8)
    paths = {PRC.twist_apart(a, PRC.CutPlane(0, 360), np.random.default_rng(k), 2.8, 360.0, T_max=1e9).truth["interface"]
             for k in range(4)}
    assert len(paths) == 1


@pytest.mark.parametrize("U_si,expect", [(0.2, "seed-flesh"), (5.0, "flesh")])
def test_a_strong_interface_tears_twist_quarter_and_spoon_alike(U_si, expect):
    st = 2.8
    a = _fruit(5004, st, interface_strength_factor=U_si, flesh_strength_factor=1.0)
    rng = np.random.default_rng(0)
    tw = PRC.twist_apart(a, PRC.CutPlane(0, 360), rng, st, 360.0, T_max=1e9)
    assert tw.truth["interface"] == expect
    q = V.pull_quarter(a, rng, st, 0, T_max=1e9, F_max=1e9)
    if expect == "flesh" and MAT.crack(st, U_si, 1.0, "peel_front")["path"] == "flesh":
        assert q.outcome == "torn"
    if expect == "seed-flesh":
        assert q.outcome == "clean"


def test_torque_follows_the_path_strength():
    st = 2.8
    a = _fruit(5005, st)
    U_si, U_f = MAT.factors(a)
    tw = PRC.twist_apart(a, PRC.CutPlane(0, 360), np.random.default_rng(0), st, 360.0, T_max=1e9)
    A, r = PRC.seed_interface(a)
    tau = min(MAT.interface_strength(st) * U_si, MAT.kappa("twist") * MAT.flesh_shear_strength(st) * U_f)
    assert tw.truth["T_needed_Nm"] == pytest.approx(tau * A * r, rel=1e-9)


def test_hypothesis_A_world_reproduces_the_former_law():
    """RELEASE_LAW 'logistic_A' (misspecified worlds only): the former power-law interface and logistic draw."""
    with MAT.release_law("logistic_A"):
        assert PRC.seed_adhesion(3.0) == pytest.approx(float(MAT.interface_strength_A(3.0)))
        assert PRC.p_clean_twist(2.8) == pytest.approx(0.5)
        a = _fruit(5006, 2.8)
        paths = {PRC.twist_apart(a, PRC.CutPlane(0, 360), np.random.default_rng(k), 2.8, 360.0, T_max=1e9)
                 .truth["interface"] for k in range(12)}
        assert paths == {"seed-flesh", "flesh"}            # the independent draw: both outcomes for one fruit
    assert MAT.RELEASE_LAW == "competition"


def test_factors_are_fixed_per_fruit_and_earlier_draws_unchanged():
    p1, p2 = sample("avocado", 1000), sample("avocado", 1000)
    assert p1["interface_strength_factor"] == p2["interface_strength_factor"]
    assert sample("avocado", 1001)["interface_strength_factor"] != p1["interface_strength_factor"]
    # the factors come from the register's extension stream (EXT_DRAW): the older entries keep their draws
    assert (p1["ripeness_stage"], p1["seed_length"], p1["_rng_state"]) == \
        (4.109399472550198, 41.96893821040927, 1838212326)          # recorded before the entries were added


def test_energy_form_keeps_the_transition_and_lowers_the_torque():
    """The fracture-energy form (competing hypothesis): same clean-release transition by construction, lower torque
    near it (sqrt(2 mu G / h) against the flesh's strength)."""
    s = np.array([1.5, 2.8, 3.0, 4.0])
    strength = MAT.p_clean(s)
    with MAT.release_form("energy"):
        energy = MAT.p_clean(s)
        a = _fruit(5003, 2.8)
        e = PRC.twist_apart(a, PRC.CutPlane(0, 360), np.random.default_rng(0), 2.8, 360.0, T_max=1e9)
    assert energy[0] < 0.1 and energy[-1] > 0.9
    assert np.allclose(energy[1:3], strength[1:3], atol=0.12)
    st = PRC.twist_apart(a, PRC.CutPlane(0, 360), np.random.default_rng(0), 2.8, 360.0, T_max=1e9)
    assert e.truth["T_needed_Nm"] < st.truth["T_needed_Nm"]
    assert MAT.RELEASE_FORM == "strength"


def test_population_form_update_accumulates_and_keeps_the_minority():
    """Hybrid mechanism across fruit: each fruit adds its log-likelihood ratio; the cap keeps both views revisable."""
    from food import avocado_belief as AB
    lo = 0.0
    for _ in range(3):
        lo, llr = AB.form_logodds_update(lo, 0.5 if lo == 0 else 1 / (1 + np.exp(-lo)),
                                         0.7 if lo == 0 else 1 / (1 + np.exp(-lo - 0.85)))
    assert lo == pytest.approx(3 * AB.logit(0.7), rel=0.02)
    lo, _ = AB.form_logodds_update(4.9, 0.5, 0.99, clip=5.0)
    assert lo == 5.0
    b = AB.AvocadoBelief.prior(n=4000, seed=1, p_energy=1 / (1 + np.exp(5.0)))
    assert 0 < b.particles["energy_form"].sum() < 100          # the minority view keeps a few particles


def test_form_evidence_counts_only_informative_contacts():
    """A squeeze says nothing about the release form: no evidence, however the particles are resampled; a torn twist
    near the transition favours the energy view."""
    from food import avocado_belief as AB
    b = AB.AvocadoBelief.prior(n=3000, seed=4)
    rng = np.random.default_rng(0)
    for _ in range(4):
        b.observe(AB.Observation("squeeze", dict(k=3.3, force_N=4.0, instrument="probe"), 0.0, "s"), rng)
    assert b.form_llr == 0.0
    b.observe(AB.Observation("twist", dict(clean=False, T_Nm=0.6, full_cut=True), 0.0, "t"), rng)
    assert b.form_llr > 0
