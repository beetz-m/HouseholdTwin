"""
Tests of the scene-arrangement knowledge base (layout_kb.py, layout_queries.json):
  - every competency question's answer equals its SPARQL gold (negations decided only where they should be)
  - the A-box reproduces the facts (items, stations, reach statuses, gaps, sight lines, height order, budgets)
  - an unmeasured reach is never read as unreachable; every left-hand item is unknown, none is out of reach
  - the closure declares exactly what the A-box holds
  - the KB's vocabulary is the CRAM L2 module's (its export), and its definitions are the module's equivalences
  - the heuristics P1-P16 are read from cram/scene_templates.py
  - the approach observability reproduces the user's measurement for the avocado at CT1 (26 / 88 / 64 deg)

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros avocado_explorer/tests/test_layout_kb.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import layout_kb as K  # noqa: E402

FACTS = json.loads(K.FACTS.read_text())


@pytest.fixture(scope="module")
def graphs():
    from rdflib import Graph
    K.build()
    g = Graph()
    for f in K.FILES:
        g.parse(f)
    k = Graph().parse(K.CLOSURE)
    return g, k


def ask(g, q):
    head = "".join(f"PREFIX {p}: <{v}>\n" for p, v in K.questions()["prefixes"].items())
    head += "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    return [tuple(str(v) for v in r) for r in g.query(head + q)]


def lname(L):
    return f"{K.safe(L['variant'])}_{L['design']}"


def test_layout_answers_equal_gold():
    pytest.importorskip("krrood.ontomatic.knowrob_queries.engine")
    import run_layout_queries
    assert run_layout_queries.main() == 0
    rec = json.loads((K.BUILD / "layout_answers.json").read_text())
    assert rec["agree"] == rec["total"] == len(K.questions()["questions"])
    assert 15 <= rec["total"] <= 30


def test_abox_reproduces_the_facts(graphs):
    from rdflib import URIRef
    g, _ = graphs
    A = K.AVO
    for L in FACTS["layouts"]:
        ln = lname(L)
        lay = K.LAY[ln]
        stations = {it["zone"] for it in L["items"].values() if it["role"] == "ToolChangerStation"}
        assert len(set(g.objects(lay, A.hasLayoutElement))) == len(L["items"]) + len(stations), ln
        for name, it in L["items"].items():
            e = K.LAY[f"{ln}__{name}"]
            assert str(g.value(e, A.elementName)) == name
            assert abs(float(g.value(e, A.topHeightM)) - it["top_m"]) < 1e-9
            assert (g.value(e, A.usedByHand) is None) == (it["hand"] is None)
            for arm, r in it.get("reach", {}).items():
                m = K.LAY[f"{ln}__{name}__reach_{arm}"]
                res = str(g.value(m, A.hasReachResult)).rsplit("#", 1)[1]
                want = "res_not_measured" if r["status"].startswith("not measured") else K.REACH[r["status"]]
                assert res == want, (ln, name, arm)
                assert (e, A.usingHandReach if arm == it["hand"] else A.otherHandReach, m) in g
        for gp in L["gaps"]:
            m = K.LAY[f"{ln}__gap__{gp['a']}__{gp['b']}"]
            res = str(g.value(m, A.hasClearanceResult)).rsplit("#", 1)[1]
            assert res == ("res_overlap" if gp["gap_m"] < 0 else "res_within_margin" if gp["below_margin"]
                           else "res_clear_of_margin")
            assert (gp["gap_m"] < FACTS["gap_min_m"]) == gp["below_margin"]          # the facts' flag and number agree
        for s in L["sight_lines"]:
            m = K.LAY[f"{ln}__sight__{s['target']}"]
            assert {str(o).rsplit("__", 1)[1] for o in g.objects(m, A.occludedBy)} == set(s["occluded_by"])
            assert abs(float(g.value(m, A.depressionDeg)) - s["depression_deg"]) < 1e-9
        assert len(ask(g, f"SELECT ?o WHERE {{ ?o a avo:HeightOrderInversion ; avo:measuredIn lay:{ln} }}")) == \
            len(L["height_order_violations"])
    for v, d in FACTS["variants"].items():
        b = K.LAY[f"budget_{K.safe(v)}"]
        short = {str(g.value(b, A[p])).endswith("short") for p in ("hasAcrossResult", "hasDepthResult",
                                                                    "hasOrientationResult")}
        assert (True in short) == (not (d["board_budget"]["across_ok"] and d["board_budget"]["depth_ok"]
                                        and d["board_budget"]["long_side_across"]))
    assert URIRef(str(K.INST) + "design_hybrid") in set(g.subjects(K.RDF.type, A.RobotDesign))


def test_unmeasured_is_never_unreachable(graphs):
    g, _ = graphs
    # the left arm is measured since 2026-11-29 (lift-held map): its readings are measured results
    rows = ask(g, "SELECT ?m ?r WHERE { ?m a avo:ReachMeasurement ; avo:reachByHand lay:hand_left ; avo:hasReachResult ?r }")
    allowed = ("res_reachable", "res_not_reachable", "res_outside_grid", "res_not_measured")
    assert rows and all(r.endswith(allowed) for _, r in rows)
    # a reading is never both "not measured" and "not reachable" (open-world honesty: unknown is not unreachable)
    assert not ask(g, "SELECT ?m WHERE { ?m avo:hasReachResult lay:res_not_measured , lay:res_not_reachable }")
    # and the module's theorem T1 holds by construction: usingHandReach and hasReachResult are functional in the KB
    for p in ("usingHandReach", "hasReachResult"):
        assert (K.AVO[p], K.RDF.type, K.OWL.FunctionalProperty) in g


def test_closure_declares_what_the_abox_holds(graphs):
    from rdflib.collection import Collection
    g, k = graphs
    n = 0
    for s, r in k.subject_objects(K.RDF.type):
        p = k.value(r, K.OWL.onProperty)
        filler = k.value(r, K.OWL.allValuesFrom)
        declared = set() if filler == K.OWL.Nothing else set(Collection(k, k.value(filler, K.OWL.oneOf)))
        assert declared == set(g.objects(s, p)), (s, p)
        n += 1
    assert n > 1000


def _canon(graph, node):
    """a class expression as a hashable canonical form (named IRIs, ('and'|'or', frozenset), ('some', p, filler))"""
    from rdflib import BNode
    from rdflib.collection import Collection
    O = K.OWL
    if not isinstance(node, BNode):
        return str(node)
    for op, key in ((O.intersectionOf, "and"), (O.unionOf, "or")):
        lst = graph.value(node, op)
        if lst is not None:
            return (key, frozenset(_canon(graph, x) for x in Collection(graph, lst)))
    if graph.value(node, O.someValuesFrom) is not None:
        return ("some", str(graph.value(node, O.onProperty)), _canon(graph, graph.value(node, O.someValuesFrom)))
    return ("other", str(node))


def test_vocabulary_and_definitions_are_the_modules():
    from rdflib import Graph
    if not K.MODULE_EXPORT.exists():
        pytest.skip(f"no module export at {K.MODULE_EXPORT} (ResearchSpace: make scene-arrangement)")
    m = Graph().parse(K.MODULE_EXPORT)
    if K.AVOCADO_EXPORT.exists():                     # the classes reused from avocado-preparation (Knife, Avocado, ...)
        m.parse(K.AVOCADO_EXPORT)
    t = Graph().parse(K.FILES[0])
    a = Graph().parse(K.FILES[1])
    declared = {str(s) for s in m.subjects(K.RDF.type, None)}
    vocab = (str(K.AVO), str(K.CRAM))
    used = {str(x) for g in (t, a) for x in g.all_nodes() if str(x).startswith(vocab)}
    used |= {str(p) for g in (t, a) for p in g.predicates() if str(p).startswith(vocab)}
    assert not used - declared, sorted(used - declared)
    for name, _ in K.DEFINED:
        mine = {_canon(t, e) for e in t.objects(K.AVO[name], K.OWL.equivalentClass)}
        theirs = {_canon(m, e) for e in m.objects(K.AVO[name], K.OWL.equivalentClass)}
        assert mine and mine == theirs, (name, mine, theirs)


def test_heuristics_from_the_templates():
    h = K.heuristics()
    assert sorted(h, key=lambda x: int(x[1:])) == [f"P{i}" for i in range(1, 17)]
    assert all(len(v) > 40 for v in h.values())
    assert set(K.HEURISTIC_MAP) == set(h)


def test_approach_observability_of_the_avocado(graphs):
    g, _ = graphs
    got = {r[0].rsplit("approach_", 1)[1]: float(r[1]) for r in ask(
        g, "SELECT ?d ?a WHERE { ?o avo:observedElement lay:CT1_hybrid__avocado ; avo:observedDirection ?d ; "
           "avo:approachSightAngleDeg ?a }")}
    for k, want in (("from_above", 26), ("from_right_side", 88), ("from_front", 64)):   # user, 2026-11-29
        assert abs(got[k] - want) < 1.0, (k, got[k])
    assert all(0 <= v <= 90 for v in got.values())


def test_capability_voxels_are_the_maps(graphs):
    """each element's voxel of the perceivability map is the map's grid point nearest to its top centre, with the map's
    view and task results; the reachability voxel of the using hand carries the map's index"""
    g, _ = graphs
    f = K.CAPABILITY / "perceive_mid.json"
    if not f.exists():
        pytest.skip("no perceivability map (cram/capability_maps.py perceive MID)")
    M = json.loads(f.read_text())
    A = K.AVO
    L = FACTS["layouts"][0]
    ln = lname(L)
    for name, it in L["items"].items():
        x, y, z = it["footprint"]["x"], it["footprint"]["y"], FACTS["counter_top"] + it["top_m"]
        v = min(M["voxels"], key=lambda w: (w["x"] - x) ** 2 + (w["y"] - y) ** 2 + (w["z"] - z) ** 2)
        vox = [o for o in g.objects(K.LAY[f"{ln}__{name}"], A.inVoxel) if "vox_perceive" in str(o)]
        assert len(vox) == 1, name
        assert abs(float(g.value(vox[0], A.voxelX)) - v["x"]) < 1e-9 and abs(float(g.value(vox[0], A.voxelZ)) - v["z"]) < 1e-9
        assert str(g.value(vox[0], A.hasHeadViewResult)).endswith("res_clear" if v["visible"] else "res_occluded")
        for tf in g.objects(vox[0], A.hasTaskFeasibility):
            t = str(g.value(tf, A.forPerceptionTask)).rsplit("task_", 1)[1]
            assert str(g.value(tf, A.hasCheckResult)).endswith("res_passed" if v[t] else "res_failed"), (name, t)
        if it["hand"] and (K.CAPABILITY / f"reach_{it['hand']}_mid.json").exists():
            R = json.loads((K.CAPABILITY / f"reach_{it['hand']}_mid.json").read_text())
            r = min(R["voxels"], key=lambda w: (w["x"] - x) ** 2 + (w["y"] - y) ** 2 + (w["z"] - z) ** 2)
            rv = g.value(K.LAY[f"{ln}__{name}"], A.inUsingHandReachVoxel)
            assert abs(float(g.value(rv, A.reachabilityIndex)) - r["index"]) < 1e-9, name
