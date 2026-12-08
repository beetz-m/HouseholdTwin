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
