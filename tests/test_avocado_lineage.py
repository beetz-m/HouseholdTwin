"""Entities, lineage, mass and the frame contract on the scene-graph template (food/avocado_lineage.py)."""
import numpy as np
import pytest

from food import avocado_lineage as LN
from food import avocado_sgt as T


@pytest.fixture(scope="module")
def ig():
    return T.load_instance(), T.label_grid()


def S(*f):
    return frozenset(T.INIT | set(f))


def test_scored_fruit_is_one_entity(ig):
    inst, G = ig
    ents = LN.entities(inst, G, S("Scored(Avocado)"))
    assert [e["name"] for e in ents] == ["Avocado"] and set(ents[0]["bodies"]) == {"HalfA", "HalfB", "Seed"}


def test_twist_divides_the_fruit_and_conserves_mass(ig):
    inst, G = ig
    before = S("Scored(Avocado)")
    after = frozenset((set(before) - {"Scored(Avocado)", "Whole(Avocado)", "SeedIn(Avocado)"})
                      | {"Apart(HalfA,HalfB)", "SeedIn(HalfA)"})
    r = LN.transition(inst, G, before, after, "TwistApart")
    assert sorted(r["created"]) == ["HalfA", "HalfB"] and r["ended"] == ["Avocado"]
    assert all(v["derived_from"] == "Avocado" for v in r["lineage"].values())
    assert r["EC28_owned"] and r["EC29_division"] and r["EC30_parent_existed"] and r["EC31_mass"]
    assert r["mass_after_g"] == pytest.approx(r["mass_before_g"])


def test_third_lift_divides_the_remainder(ig):
    inst, G = ig
    base = {"Scored(Avocado)", "Quartered(Avocado)", "Lifted(Q1)", "Lifted(Q2)"}
    r = LN.transition(inst, G, S(*base), S(*base, "Lifted(Q3)"), "LiftQuarter")
    assert sorted(r["created"]) == ["Q3", "Q4"] and r["ended"] == ["Avocado"]
    assert r["EC29_division"] and r["EC31_mass"]


def test_slices_belong_to_their_half(ig):
    inst, G = ig
    pre = frozenset({"Apart(HalfA,HalfB)", "SeedOut(HalfA)", "Sliced(HalfA)", "Peeled(HalfA_Slice1)"})
    r = LN.transition(inst, G, pre, pre | {"Sliced(HalfB)"}, "SlicePiece")   # was the generic-slice defect
    assert r["EC28_owned"] and r["EC31_mass"] and sorted(r["created"]) == [f"HalfB_Slice{j}" for j in range(1, 5)]


def test_undeclared_removal_is_caught(ig):
    inst, G = ig
    pre = frozenset({"Apart(HalfA,HalfB)", "SeedOut(HalfA)", "Sliced(HalfA)"})
    r = LN.transition(inst, G, pre, pre | {"Peeled(HalfA_Slice1)"}, "SlicePiece")   # skin gone without a peel
    assert not r["EC28_owned"] and "skin" in r["undeclared_removal_g"]
    assert LN.transition(inst, G, pre, pre | {"Peeled(HalfA_Slice1)"}, "PeelSkin")["EC28_owned"]


def test_frame_contract():
    a = T.TemplateState(T.INIT)
    b = T.TemplateState(T.INIT, covered_deg=180.0)
    assert LN.frame_check(a, b, "CutRoundSeed") == ({"covered_deg"}, set())
    assert LN.frame_check(a, b, "TwistApart") == ({"covered_deg"}, {"covered_deg"})
    assert set(LN.RULES) >= set(T.l3().AXIOMS) - {"Waiting", "Serve"}


def test_implicit_patients():
    assert LN.patients("TwistApart", {}) == ["Avocado"]
    assert LN.patients("LiftQuarter", dict(k=3)) == ["Avocado"] and LN.patients("LiftQuarter", dict(k=4)) == ["Q4"]
    assert LN.patients("PeelSeedCoat", {}, frozenset({"Apart(HalfA,HalfB)"})) == ["HalfA"]
    assert LN.patients("PeelSeedCoat", {}, frozenset({"Sliced(HalfA)"}))[0] == "HalfA_Slice1"


def test_effect_locality_and_seed_holder():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import lineage_eval as LE
    L3 = LE.l3_module()
    S = frozenset({"Apart(HalfA,HalfB)", "SeedOut(HalfA)", "Sliced(HalfA)"})
    at = dict(piece="HalfA_Slice1", switches=[])
    assert LE.effect_local("PeelSkin", at, S, S | {"Peeled(HalfA_Slice1)"}, L3.PARENT) == []
    assert LE.effect_local("PeelSkin", at, S, S | {"Peeled(Q1)"}, L3.PARENT) == ["+Peeled(Q1)"]   # fault F4
    assert LE.seed_holder_ok(frozenset({"SeedIn(HalfA)", "Apart(HalfA,HalfB)"}), {"HalfA", "HalfB"})
    assert not LE.seed_holder_ok(frozenset({"SeedIn(HalfA)"}), {"Avocado"})                     # fault F2
