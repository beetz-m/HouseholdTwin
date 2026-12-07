"""SDT core belief (food/avocado_core.py) and entity designators (krr/designator.py): the properties the plan's
phase 1 relies on (docs/SDT_CORE_PLAN.md)."""
import numpy as np
import pytest

from food import avocado_core as C
from food import avocado_emulation as EM
from food import avocado_scm as M
from krr import designator as D


@pytest.fixture(scope="module")
def pop():
    return M.Population(4, fixed=dict(M.CODE_LAWS))


def _events(seed=7):
    w = EM.HiddenFruit.draw(dict(M.CODE_LAWS), seed, register_seed=10000 + seed)
    ev = [C.geometry_event("g1", "length_mm", dict(value=102.0)), C.geometry_event("g2", "mass_g", dict(value=205.0))]
    _, o = w.step("SqueezeTest", dict(F_max_N=2.0, instrument="probe"))
    ev.append(C.mechanics_event("m1", "SqueezeTest", dict(F_max_N=2.0, instrument="probe"), o))
    _, o = w.step("CutRoundSeed", dict(F_max_N=40.0))
    ev.append(C.mechanics_event("m2", "CutRoundSeed", dict(F_max_N=40.0), o))
    return ev


def core(pop, ev):
    return C.CoreBelief(pop, nA=800, seed=3, events=list(ev), K=8)


def test_channels_are_checked():
    with pytest.raises(ValueError):
        C.geometry_event("x", "squeeze", {})
    with pytest.raises(ValueError):
        C.mechanics_event("x", "length_mm", {}, {})


def test_add_is_idempotent_and_changes_the_version(pop):
    ev = _events()
    b = core(pop, ev[:2])
    v0 = b.version
    assert b.add(ev[2]) and b.version != v0
    assert not b.add(ev[2])


def test_version_ignores_the_order_of_geometry_but_not_of_mechanics(pop):
    ev = _events()
    a = core(pop, ev)
    b = core(pop, [ev[1], ev[0], ev[2], ev[3]])
    c = core(pop, [ev[0], ev[1], ev[3], ev[2]])
    assert a.version == b.version
    assert a.version != c.version


def test_merge_of_two_logs_answers_like_the_full_log(pop):
    ev = _events()
    full = core(pop, ev)
    merged = C.merge(core(pop, [ev[0], ev[2], ev[3]]), core(pop, [ev[1]]))
    assert merged.version == full.version
    assert merged.ripeness()["mean"] == pytest.approx(full.ripeness()["mean"], abs=1e-12)
    assert merged.size()["mass_g"]["mean"] == pytest.approx(full.size()["mass_g"]["mean"], abs=1e-12)


def test_probabilities_are_probabilities(pop):
    b = core(pop, _events())
    pr = b.predict("TwistApart", dict(T_max_Nm=1.5))
    assert sum(d["p"] for d in pr.values()) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= b.p_clean() <= 1.0 and 0.0 <= b.p_coat_in_flesh() <= 1.0
    w, comps = b.mechanics()
    assert len(comps) == 8 and np.isclose(w.sum(), 1.0)


def test_designators_equate_derive_and_ground(pop):
    ev = _events()
    d1 = D.EntityDesignator(dict(said="the ripe avocado"), core(pop, ev[:2]))
    d2 = D.EntityDesignator(dict(seen="avocado on the board"), core(pop, ev[2:]))
    D.equate(d1, d2, C.merge)
    assert d1.belief is d2.belief and d1.belief.version == core(pop, ev).version
    assert d2.id in d1.equated_with and d1.id in d2.equated_with
    half = D.derive(d1, dict(piece="half with the seed"), lambda e: core(pop, e))
    quarter = D.derive(half, dict(piece="quarter"), lambda e: core(pop, e))
    assert D.lineage(quarter) == [half.id, d1.id]
    assert half.belief.version == d1.belief.version
    g = d1.grounding(n=5)
    assert g["belief_version"] == d1.belief.version and len(g["hypotheses"]) == 5
    assert all({"theta", "xi", "x0", "geometry"} <= set(h) for h in g["hypotheses"])
