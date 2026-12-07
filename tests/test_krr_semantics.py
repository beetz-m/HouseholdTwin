"""Tests of the KR&R semantics (docs/KRR_SEMANTICS.md §6, §10): verdict rule, Kleene connectives, the sequential
refinement's error bound, the open-world mapping into the decision KB and demand-driven evaluation."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cram"))

from krr import (Demand, Verdict, bound_verdict, clopper_pearson, properties_of, refine, refine_many,  # noqa: E402
                 sampled_atom, weighted_atom)

T, F, U = Verdict.TRUE, Verdict.FALSE, Verdict.UNKNOWN


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(5, 120, 0.05)
    assert lo == pytest.approx(0.0137, abs=5e-4) and hi == pytest.approx(0.0946, abs=5e-4)
    assert clopper_pearson(0, 80, 0.05)[0] == 0.0 and clopper_pearson(80, 80, 0.05)[1] == 1.0


def test_verdict_rule():
    assert bound_verdict(0, 120, 0.05) is T          # [0, 0.030]
    assert bound_verdict(5, 120, 0.05) is U          # the doc's example: [0.014, 0.095] straddles 0.05
    assert bound_verdict(30, 120, 0.05) is F
    assert bound_verdict(1, 80, 0.05) is U           # a single stuck fruit in the quartering sample decides nothing


def test_kleene():
    assert (T & U) is U and (F & U) is F and (T & T) is T
    assert (T | U) is T and (F | U) is U and (F | F) is F
    assert ~U is U and ~T is F


@pytest.mark.parametrize("p,bound,wrong", [(0.03, 0.05, F), (0.05, 0.05, F), (0.08, 0.05, T), (0.5, 0.6, F)])
def test_sequential_error_bound(p, bound, wrong):
    """Over many repetitions, a wrong definite verdict occurs at most alpha of the time (plus 3 sigma)."""
    rng, alpha, reps = np.random.default_rng(0), 0.05, 1500
    bad = 0
    for _ in range(reps):
        a = refine(lambda n, j: (int(rng.binomial(n, p)), n), "within", "x", bound, n1=60, max_looks=4, alpha=alpha)
        bad += a.verdict is wrong
    assert bad / reps <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)


def test_refine_many_keeps_first_definite_and_continues_for_the_rest():
    calls = []

    def count(n, j):
        calls.append(n)
        return {"stuck": (0, n), "torn": (int(0.05 * n), n)}     # stuck clearly fine; torn sits at its bound 0.05
    atoms = refine_many(count, {"stuck": 0.05, "torn": 0.05}, "route_halve", n1=120, max_looks=3)
    assert atoms["stuck"].verdict is T and atoms["stuck"].looks == 1
    assert atoms["torn"].verdict is U and atoms["torn"].looks == 3 and calls == [120, 240, 480]


def test_weighted_atom_contains_its_estimate():
    a = weighted_atom("withinBruiseBound", "f", 0.01, 400, 0.02)
    assert a.lo <= 0.01 <= a.hi and a.kind == "weighted"


DEFINED = [("AdmissibleRoute", "", ("and", "RouteOption", ("value", "withinStuckBound", True),
                                     ("value", "withinTornBound", True))),
           ("InadmissibleRoute", "", ("and", "RouteOption", ("or", ("value", "withinStuckBound", False),
                                                              ("value", "withinTornBound", False)))),
           ("NovelFruit", "", ("and", "FruitBelief", ("value", "beyondExperience", True)))]


def test_properties_of_reads_the_definition():
    assert properties_of(DEFINED[1][2]) == {"withinStuckBound", "withinTornBound"}


def test_demand_evaluates_only_what_a_query_needs_and_reevaluates_after_a_belief_change():
    evaluated = []

    def oracle(s):
        evaluated.append(s)
        return {"withinStuckBound": sampled_atom("withinStuckBound", s, 0, 120, 0.05),
                "withinTornBound": sampled_atom("withinTornBound", s, 5, 120, 0.05)}
    dem = Demand(DEFINED)
    dem.register(("withinStuckBound", "withinTornBound"), lambda: ["halve", "quarter"], oracle)
    assert dem.ensure("entity(B, [a, 'NovelFruit'])", "v1") == [] and evaluated == []     # not needed: not computed
    new = dem.ensure("entity(R, [a, 'AdmissibleRoute', ['routeName', N]])", "v1")
    assert evaluated == ["halve", "quarter"] and len(new) == 4
    dem.ensure("entity(R, [a, 'InadmissibleRoute'])", "v1")                                # cached for v1
    assert evaluated == ["halve", "quarter"]
    dem.ensure("entity(R, [a, 'AdmissibleRoute'])", "v2")                                  # new belief version
    assert evaluated == ["halve", "quarter", "halve", "quarter"]


def test_open_world_mapping_into_the_decision_kb():
    """TRUE -> true, FALSE -> false, UNKNOWN -> no assertion; a ProjectedAtom record keeps the undetermined case."""
    rdflib = pytest.importorskip("rdflib")
    import avocado_decision_kb as D
    g = rdflib.Graph()
    D.tbox(g)
    atoms = [sampled_atom("withinStuckBound", "route_halve", 0, 120, 0.05).as_dict(),
             sampled_atom("withinTornBound", "route_halve", 5, 120, 0.05).as_dict()]
    D.abox(g, dict(routes=[dict(name="halve", rank=1, torn=5 / 120, stuck=0.0, stuck_ok=True, torn_ok=None)],
                   atoms=atoms))
    h = D.LIVE["route_halve"]
    assert (h, D.AVO.withinStuckBound, rdflib.Literal(True)) in g
    assert not list(g.objects(h, D.AVO.withinTornBound))
    und = [s for s in g.subjects(D.AVO.verdict, rdflib.Literal("undetermined", datatype=rdflib.XSD.string))]
    assert len(und) == 1
    assert (D.AVO["InadmissibleRoute"], rdflib.OWL.equivalentClass, None) in g


def test_unevaluated_routes_are_written_without_values():
    """route options exist before a query demands their atoms: no probabilities, no verdicts asserted"""
    rdflib = pytest.importorskip("rdflib")
    import avocado_decision_kb as D
    g = D.abox(D.tbox(rdflib.Graph()), dict(routes=[dict(name="halve", rank=1, torn=None, stuck=None, stuck_ok=None,
                                                         torn_ok=None)]))
    h = D.LIVE["route_halve"]
    assert (h, rdflib.RDF.type, D.AVO.RouteOption) in g
    assert not list(g.objects(h, D.AVO.pTorn)) and not list(g.objects(h, D.AVO.withinStuckBound))


def test_adequacy_table_matches_the_definitions():
    """O1: every decision point answered by a defined class lists exactly the properties its definition tests, and
    every property has a sort and an evaluation mode"""
    import avocado_decision_kb as D
    from krr.adequacy import ATOMS, DECISION_POINTS, OUTSIDE_KB, mode_of
    defined = {n: e for n, _, e in D.DEFINED}
    for sc, dec, q, cls, props in DECISION_POINTS:
        assert all(p in ATOMS for p in props)
        if cls in defined:
            assert set(props) == properties_of(defined[cls]), cls
        if mode_of(props) == "outside-kb":
            assert (sc, dec) in OUTSIDE_KB


def test_abstraction_ledger_is_consistent():
    from krr import abstraction_ledger as L
    for k, a in L.ASSERTIONS.items():
        assert a[0] in L.VIEWS, k
        assert a[2] in ("abstraction", "idealization", "discretization", "model-conflict"), k
        assert a[7] in ("holds", "false", "unchecked", "conflict", "partly"), k
    for k, c in L.CONFLICTS.items():
        assert c[0] in L.VIEWS, k
    for task, (refs, _, _) in L.TASKS.items():
        for r in refs:
            assert r in L.ASSERTIONS or r in L.CONFLICTS, (task, r)


def test_pooled_refinement_keeps_the_error_bound():
    """Pooling the looks (union bound, no independence needed): wrong definite verdicts at most alpha, with the true
    probability just past the bound (the hardest case)."""
    import numpy as np
    from krr import verdict as V
    rng = np.random.default_rng(11)
    p_true, b, alpha, wrong, reps = 0.06, 0.05, 0.05, 0, 600
    for _ in range(reps):
        a = V.refine_many(lambda n, j: {"x": (int(rng.binomial(n, p_true)), n)}, {"x": b}, "s", n1=80, max_looks=4,
                          alpha=alpha, pooled=True)["x"]
        wrong += a.verdict is V.Verdict.TRUE                    # certified within the bound although p > b
    assert wrong / reps <= alpha


def test_undetermined_reasons():
    from krr import verdict as V
    assert V.undetermined_reason(39, 1000, 0.05, 0.003)[0] == "budget"
    assert V.undetermined_reason(50, 1000, 0.05, 0.003) == ("belief", 0)
    r, need = V.undetermined_reason(25, 640, 0.05, 0.0016)
    assert r == "budget" and 1000 < need < 10000


def test_extra_looks_decide_a_budget_atom():
    import numpy as np
    from krr import verdict as V
    rng = np.random.default_rng(3)
    cnt = lambda n, j: {"x": (int(rng.binomial(n, 0.039)), n)}   # noqa: E731  (the hands quarter atom)
    short = V.refine_many(cnt, {"x": 0.05}, "s", n1=80, max_looks=4, extra_looks=0)["x"]
    assert short.verdict is V.Verdict.UNKNOWN and short.reason == "budget"
    long_ = V.refine_many(cnt, {"x": 0.05}, "s", n1=80, max_looks=4, extra_looks=3, n_cap=20000)["x"]
    assert long_.verdict is V.Verdict.TRUE and long_.n <= 20000


def test_weighted_atom_at_certainty_with_fractional_ess():
    """p = 1 with a fractional effective sample size: k must not exceed n (it did: NaN interval, 'undetermined')."""
    from krr import Verdict, weighted_atom
    for ne in (1.5, 2000.6, 3000.5):
        assert weighted_atom("x", "s", 1.0, ne, 0.02).verdict is Verdict.FALSE
    for ne in (2000.6, 3000.5):                  # certifying p <= 0.02 from p = 0 needs a large effective sample
        assert weighted_atom("x", "s", 0.0, ne, 0.02).verdict is Verdict.TRUE
    assert weighted_atom("x", "s", 0.0, 1.5, 0.02).verdict is Verdict.UNKNOWN
