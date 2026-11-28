"""
Tests of the avocado explorer:
  - every competency question's answer equals its SPARQL gold (and negations are decided only where they should be)
  - the knowledge base's parts are the twin's part graph, with the twin's masses
  - every part with a view key has its meshes, and every mesh file belongs to a part
  - the nesting the A-box states (liesDirectlyInside) holds in the exported geometry
  - the visualization goals are parsed and checked

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q avocado_explorer/tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import avokb  # noqa: E402

PARTS = HERE / "build/web/parts.json"


def graph():
    from rdflib import Graph
    g = Graph()
    for f in avokb.FILES:
        g.parse(f)
    return g


def test_answers_equal_gold():
    pytest.importorskip("krrood.ontomatic.knowrob_queries.engine")
    import run_queries
    assert run_queries.main() == 0
    rec = json.loads((avokb.BUILD / "answers.json").read_text())
    assert rec["agree"] == rec["total"] == len(avokb.questions()["questions"])


def test_parts_are_the_twin_part_graph():
    from rdflib import URIRef
    from food.avocado import Avocado
    inst = json.loads((ROOT / "assets/food/avocado_4/instance.json").read_text())
    parts = Avocado(seed=inst["seed"]).parts()
    g, q = graph(), avokb.questions()
    avo, ns = q["prefixes"]["avo"], q["prefixes"]["inst"]
    for p in parts:
        s = URIRef(ns + p.key)
        assert (s, URIRef(avo + "usdPath"), None) in g, p.key
        m = inst["parts"].get(p.path, {}).get("mass_g")
        if m is not None:
            got = float(next(g.objects(s, URIRef(avo + "mass_g"))))
            assert abs(got - m) < 1e-3, (p.key, got, m)


def test_meshes_map_to_parts_both_ways():
    doc = json.loads(PARTS.read_text())
    g, q = graph(), avokb.questions()
    from rdflib import URIRef
    keys = {str(o) for o in g.objects(None, URIRef(q["prefixes"]["avo"] + "viewKey"))}
    with_mesh = {k for k, p in doc["parts"].items() if p["meshes"] or p.get("points")}
    assert keys == with_mesh
    files = {f.relative_to(PARTS.parent).as_posix() for f in (PARTS.parent / "meshes").rglob("*.glb")}
    named = set()
    for p in doc["parts"].values():
        for v in p["meshes"].values():
            named |= {v} if isinstance(v, str) else {x for x in v if x}
    assert named <= files and files <= named
    assert doc["cut_failures"] == []


def test_nesting_holds_in_the_geometry():
    """inner lies directly inside outer: every vertex of inner (pulled 0.1 mm towards its centre) lies inside the convex
    hull of outer (the hull of a shell is the hull of its outer surface); a part between two others fails this"""
    trimesh = pytest.importorskip("trimesh")
    from rdflib import URIRef
    from scipy.spatial import Delaunay
    g, q = graph(), avokb.questions()
    avo, ns = q["prefixes"]["avo"], q["prefixes"]["inst"]
    base = PARTS.parent / "meshes/whole"
    pairs = [(str(s)[len(ns):], str(o)[len(ns):]) for s, o in g.subject_objects(URIRef(avo + "liesDirectlyInside"))]
    assert len(pairs) >= 15
    for inner, outer in pairs:
        a, b = (trimesh.load(base / f"{k}.glb", force="mesh") for k in (inner, outer))
        v = a.vertices[::7]
        c = v.mean(0)
        d = v - c
        v = c + d * (1 - 1e-4 / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9))
        hull = Delaunay(b.convex_hull.vertices)
        outside = (hull.find_simplex(v) < 0).mean()
        assert outside == 0, (inner, outer, f"{outside:.1%} of the inner part's vertices outside")


def test_visualization_goals():
    core, d = avokb.split("entity(P, [a, 'EdiblePart']), show(P, green), label(P, 'x, y'), cut(quarter)")
    assert core == "entity(P, [a, 'EdiblePart'])"
    assert [x.name for x in d] == ["show", "label", "cut"]
    cmds = avokb.apply(d, [{"P": "https://aicor.knowledge/household/food/avocado_4#seed"}])
    assert {"op": "cut", "target": None, "plane": "quarter"} in cmds
    assert any(c["op"] == "label" and c["text"] == "x, y" for c in cmds)
    with pytest.raises(avokb.VizRejected):
        avokb.apply(avokb.split("entity(P, [a, 'X']), show(P, purple)")[1], [{"P": "p"}])
    with pytest.raises(avokb.VizRejected):
        avokb.split("show(P)")


def test_scene_bodies_exist_in_the_kitchen():
    """every avo:sceneBody pattern names at least one body of the lab's recorded kitchen (when the recording is here),
    and the CRAMERA view of a query names patterns, not explorer meshes"""
    import fnmatch
    from rdflib import URIRef
    rec = ROOT / "cram/cramera_data_lab/scenes/avocado_halve_pit/scene.json"
    if not rec.exists():
        pytest.skip("no lab recording (cram/avocado_lab.sh --do ... --name avocado_halve_pit)")
    bodies = list(json.loads(rec.read_text())["classes"]["bodies"])
    g, q = graph(), avokb.questions()
    pats = {str(o) for o in g.objects(None, URIRef(q["prefixes"]["avo"] + "sceneBody"))}
    assert len(pats) >= 10
    for p in pats:
        assert fnmatch.filter(bodies, p), f"{p} matches no body of the kitchen"
    v = avokb.Views()
    step = q["prefixes"]["inst"] + "remove_seed"
    assert "spoon.stl" in v.scene_bodies(step) and "avocado_seed_*" in v.scene_bodies(step)


def test_formatted_queries_answer_the_same():
    """the canonical indented form (kql, as in the WindVRB panes) of every question gives the same answers and view"""
    pytest.importorskip("krrood.ontomatic.knowrob_queries.engine")
    kb = avokb.AvocadoKB()
    for x in avokb.questions()["questions"]:
        f = avokb.formatted(x["query"])
        assert "\n" in f or len(f) < 80, x["id"]
        a, b = kb.ask(x["query"]), kb.ask(f)
        assert (a["status"], (a["closed"] or {}).get("rows"), a["view"]) == (b["status"], (b["closed"] or {}).get("rows"), b["view"]), x["id"]
    a = kb.ask("entity(P, [a, 'EdiblePart']), highlight(P, green)")
    assert a["view"] and all(c["op"] == "show" and c["colour"] == "green" for c in a["view"])
