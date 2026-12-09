"""The squeeze likelihood takes the instrument's noise at each particle's predicted stiffness, not at the reading.

Regression (2026-12-08, hands benchmark p3on fruit 1008): a low hand reading (0.38 N/mm, true about 4) was scored with
the 13 % error the hand has at 0.38 instead of the ~50 % it has at the fruit's real stiffness; one particle survived and
the belief said stage 3.25 +- 0.003 for a fruit at 2.34."""
import numpy as np

from food import avocado_belief as AB


def _belief_after(k_reading, instrument="hand"):
    b = AB.AvocadoBelief.prior(n=4000, seed=3)
    rng = np.random.default_rng(0)
    b.observe(AB.Observation("squeeze", dict(k=k_reading, force_N=4.0, instrument=instrument), 0.0, "test"), rng)
    return b


def test_low_hand_reading_does_not_collapse_the_belief():
    b = _belief_after(0.38)
    st = b.summary()["ripeness_stage"]
    assert st["sd"] > 0.2, st
    assert b.ess() > 100


def test_a_precise_instrument_still_informs():
    prior_sd = AB.AvocadoBelief.prior(n=4000, seed=3).summary()["ripeness_stage"]["sd"]
    st = _belief_after(3.3, instrument="thumb").summary()["ripeness_stage"]
    assert st["sd"] < prior_sd


def test_a_reading_is_never_zero_or_negative():
    """Multiplicative (lognormal) reading noise (2026-12-08): a 1 N hand press has ~50-90 % relative error, and the
    former Gaussian error read k <= 0 in a few % of presses."""
    from food.end_effector import squeeze_reading
    rng = np.random.default_rng(1)
    ks = [squeeze_reading("hand", 1.0, k0, rng) for k0 in (7.0, 3.3, 1.8) for _ in range(3000)]
    assert min(ks) > 0


def test_squeeze_posterior_is_calibrated_and_unbiased():
    """Simulation-based calibration: truth from the prior, a reading from the instrument's own noise model, the
    posterior's mean error and z-scores. Before the likelihood was normalised (1/sd per particle) the hand's
    posterior leaned unripe (stiff particles have the widest sd)."""
    from food.end_effector import squeeze_reading
    rng = np.random.default_rng(7)
    errs, zs = [], []
    for i in range(400):
        b = AB.AvocadoBelief.prior(n=2000, seed=100 + i)
        j = int(rng.integers(b.n))
        s_true = float(b.particles["ripeness_stage"][j])
        k_true = float(AB.derived({k: v[j:j + 1] for k, v in b.particles.items()})["squeeze_k_N_per_mm"][0])
        k = squeeze_reading("hand", 4.0, k_true, rng)
        b.observe(AB.Observation("squeeze", dict(k=k, force_N=4.0, instrument="hand"), 0.0, "sbc"), rng)
        st = b.summary()["ripeness_stage"]
        errs.append(st["mean"] - s_true)
        zs.append((st["mean"] - s_true) / st["sd"])
    errs, zs = np.array(errs), np.array(zs)
    assert abs(errs.mean()) < 0.12, errs.mean()          # ~3 standard errors at n = 400 (unnormalised: -0.17,
    #                                                       the former Gaussian: -0.39, both over 600 fruit)
    assert np.mean(np.abs(zs) > 2) < 0.12, np.mean(np.abs(zs) > 2)


def _wait_sbc(stale, n=300, instrument="probe"):
    """Exam squeeze, 48 h on the counter (truth at its own rate, belief by prediction), squeeze again; returns the
    posterior errors and z-scores against the true stage after the wait. ``stale``: the second reading uses the
    fruit's stage at the exam (the bug found 2026-12-09)."""
    from food.end_effector import squeeze_reading
    rng = np.random.default_rng(21)
    errs, zs = [], []
    for i in range(n):
        b = AB.AvocadoBelief.prior(n=2000, seed=500 + i)
        j = int(rng.integers(b.n))
        hp = {k: float(v[j]) for k, v in b.particles.items() if k in AB.RANDOM}
        hp["testa_adheres_to"] = "seed"
        s0 = hp["ripeness_stage"]
        k0 = float(AB.derived(AB.truth_particle(hp, s0))["squeeze_k_N_per_mm"][0])
        b.observe(AB.Observation("squeeze", dict(k=squeeze_reading(instrument, 4.0, k0, rng), force_N=4.0,
                                                 instrument=instrument), 0.0, "exam"), rng)
        b.predict(48.0, rng)
        s1 = min(5.0, s0 + hp["ripening_rate"] * 2.0)
        k1 = float(AB.derived(AB.truth_particle(hp, s0 if stale else s1))["squeeze_k_N_per_mm"][0])
        b.observe(AB.Observation("squeeze", dict(k=squeeze_reading(instrument, 4.0, k1, rng), force_N=4.0,
                                                 instrument=instrument), 48.0, "after the wait"), rng)
        st = b.summary()["ripeness_stage"]
        errs.append(st["mean"] - s1)
        zs.append((st["mean"] - s1) / st["sd"])
    return np.array(errs), np.array(zs)


def test_the_belief_follows_the_fruit_through_the_wait():
    """Calibration across the 48 h wait (the hybrid's waited fruit were 0.36-0.55 stage too unripe in the benchmark):
    with the fruit's current stage the posterior is unbiased; with the stale exam stage it lags."""
    errs, zs = _wait_sbc(stale=False)
    assert abs(errs.mean()) < 0.08, errs.mean()
    assert np.mean(np.abs(zs) > 2) < 0.10, np.mean(np.abs(zs) > 2)
    errs_stale, _ = _wait_sbc(stale=True, n=120)
    assert errs_stale.mean() < -0.25, errs_stale.mean()          # the bug's signature, kept as a contrast
