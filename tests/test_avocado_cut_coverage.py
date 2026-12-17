"""HiddenFruit's cut takes the executive's coverage (cramera-aicor workbench, 2026-12-17): below 355 deg a flesh bridge
stays (partly scored), the fruit remembers how far the cut went, and the twist then has to break the bridge."""
import numpy as np

from food import avocado_emulation as EM
from food import avocado_scm as M


def _fruit(i):
    return EM.HiddenFruit.draw(dict(M.CODE_LAWS), i, s0=4.0, register_seed=10000 + i)


def test_default_cut_is_unchanged():
    f = _fruit(0)
    br, obs = f.step("CutRoundSeed", {"F_max_N": 40.0})
    assert br == "scored" and obs["covered_deg"] == 360.0 and f.covered_deg == 360.0


def test_short_turn_leaves_a_bridge_and_the_fruit_remembers_it():
    f = _fruit(0)
    br, obs = f.step("CutRoundSeed", {"F_max_N": 40.0, "coverage_deg": 300.0})
    assert br == "partly scored" and obs["covered_deg"] == 300.0 and f.covered_deg == 300.0
    assert _fruit(0).step("CutRoundSeed", {"F_max_N": 40.0, "coverage_deg": 356.0})[0] == "scored"


def test_the_bridge_makes_the_twist_stick_more_often():
    def stuck(cov):
        n = 0
        for i in range(300):
            f = _fruit(i)
            f.step("CutRoundSeed", {"F_max_N": 40.0, "coverage_deg": cov})
            n += f.step("TwistApart", {"T_max_Nm": 1.5})[0] == "stuck"
        return n
    assert stuck(200.0) > stuck(360.0)
