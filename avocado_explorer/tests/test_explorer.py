"""
Tests of the avocado explorer:
  - every competency question's answer equals its SPARQL gold (and negations are decided only where they should be)
  - the knowledge base's parts are the twin's part graph, with the twin's masses
  - every part with a view key has its meshes, and every mesh file belongs to a part
  - the nesting the A-box states (liesDirectlyInside) holds in the exported geometry
  - the visualization goals are parsed and checked
  - the preparation (prep_kb.py): the pieces' meshes and the knowledge base's pieces map both ways, the board only
    moves and turns the kitchen's pieces, the bruise limits are food/end_effector.py's, the scoreboard is reproduced
    from the held-out records and the misses count exactly the failed fruits, the new names do not reuse old ones,
    and the new views leave the old questions' views unchanged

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
import explorer_kb  # noqa: E402

PARTS = HERE / "build/web/parts.json"


def graph():
    from rdflib import Graph
    g = Graph()
    for f in avokb.FILES + avokb.CHANGE_FILES:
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
    for pc in doc.get("pieces", {}).values():
        named |= {t["file"] for t in pc["tissues"].values()}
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
    tissue = URIRef(q["prefixes"]["avo"] + "pieceBody")
    piece_bodies = {str(o) for o in g.objects(None, tissue)}     # the preparation's pieces: the vignette recordings
    assert len(pats - piece_bodies) >= 10
    for p in pats - piece_bodies:
        assert fnmatch.filter(bodies, p), f"{p} matches no body of the kitchen"
    seen = set()
    for f in rec.parent.parent.glob("*/scene.json"):
        try:
            seen |= set(json.loads(f.read_text())["classes"]["bodies"])
        except (KeyError, ValueError):
            continue
    recorded = {b for b in piece_bodies if b in seen}
    assert not piece_bodies or recorded, "no piece body of the knowledge base occurs in any recording"
    if any(f.parent.name.startswith("vignette_") for f in rec.parent.parent.glob("*/scene.json")):
        # every peeled-quarter tissue occurs in the vignette recordings (a recording lists the bodies at its end: the
        # quarters in their skin are swapped for the peeled ones; slices and halves depend on the run)
        quarters = {b for b in piece_bodies if b.startswith("avocado_quarter_") and "_peeled_" in b}
        assert quarters <= seen, sorted(quarters - seen)[:5]
    v = avokb.Views()
    step = q["prefixes"]["inst"] + "remove_seed"
    assert "spoon.stl" in v.scene_bodies(step) and "avocado_seed_*" in v.scene_bodies(step)


def test_formatted_queries_answer_the_same():
    """the canonical indented form (kql, as in the WindVRB panes) of every question gives the same answers and view"""
    pytest.importorskip("krrood.ontomatic.knowrob_queries.engine")
    kb = explorer_kb.ExplorerKB()
    for x in avokb.questions()["questions"]:
        f = avokb.formatted(x["query"])
        assert "\n" in f or len(f) < 80, x["id"]
        a, b = kb.ask(x["query"]), kb.ask(f)
        assert (a["status"], (a["closed"] or {}).get("rows"), a["view"]) == (b["status"], (b["closed"] or {}).get("rows"), b["view"]), x["id"]
    a = kb.ask("entity(P, [a, 'EdiblePart']), highlight(P, green)")
    assert a["view"] and all(c["op"] == "show" and c["colour"] == "green" for c in a["view"])


# ------------------------------------------------------------------------------------------------ the preparation
def test_piece_meshes_match_the_knowledge_base():
    """every piece tissue of the knowledge base (avo:pieceMesh) has its mesh on the board, and every mesh a tissue"""
    from rdflib import URIRef
    doc = json.loads(PARTS.read_text())
    if not doc.get("pieces"):
        pytest.skip("no pieces exported (cram/meshes/avocado_4 is PC-only: export_meshes.py --pieces)")
    g, q = graph(), avokb.questions()
    keys = {str(o) for o in g.objects(None, URIRef(q["prefixes"]["avo"] + "pieceMesh"))}
    meshes = {f"{n}/{t}" for n, pc in doc["pieces"].items() for t in pc["tissues"]}
    assert keys == meshes
    for k in meshes:
        assert (PARTS.parent / doc["pieces"][k.split("/")[0]]["tissues"][k.split("/")[1]]["file"]).exists(), k


def test_board_only_moves_and_turns_the_pieces():
    """each piece's board matrix is a rotation about the vertical plus a translation, and the pieces stand on the
    board (their lowest vertex at z ~ 0)"""
    trimesh = pytest.importorskip("trimesh")
    doc = json.loads(PARTS.read_text())
    if not doc.get("pieces"):
        pytest.skip("no pieces exported")
    for name, pc in doc["pieces"].items():
        M = np.asarray(pc["matrix"]).reshape(4, 4).T
        R = M[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-5) and abs(np.linalg.det(R) - 1) < 1e-5, name
        assert np.allclose(R[2], [0, 0, 1], atol=1e-6) and np.allclose(M[3], [0, 0, 0, 1]), name
        zmin = min(float((trimesh.load(PARTS.parent / t["file"], force="mesh").vertices[:, 2] + M[2, 3]).min())
                   for t in pc["tissues"].values())
        assert -0.004 < zmin < 0.02, (name, zmin)


def test_bruise_limits_are_the_end_effector_model():
    """the DERIVED bruise forces in the knowledge base equal food/end_effector.py bruise_force at their stage"""
    from rdflib import URIRef
    from food import end_effector as EE
    from food.avocado import Avocado, flesh_E_MPa, penetrometer_force
    import prep_kb
    inst = json.loads((ROOT / "assets/food/avocado_4/instance.json").read_text())
    D = Avocado(seed=inst["seed"]).D * 1e3
    g, q = graph(), avokb.questions()
    A = lambda p: URIRef(q["prefixes"]["avo"] + p)   # noqa: E731
    ee_key = {v[0]: k for k, v in prep_kb.EE_IND.items()}
    n = 0
    for b in g.subjects(A("bruiseForceN"), None):
        F = float(next(g.objects(b, A("bruiseForceN"))))
        st = float(next(g.objects(next(g.objects(b, A("atStage"))), A("stageValue"))))
        key = ee_key[str(next(g.objects(b, A("ofInstrument")))).rsplit("#", 1)[1]]
        want = float(EE.bruise_force(penetrometer_force(st), flesh_E_MPa(st), D, key))
        assert abs(F - want) <= 1e-3 * max(1.0, want), (key, st, F, want)
        n += 1
    assert n == len(EE.INSTRUMENTS) * len(prep_kb.STAGES)


def test_scoreboard_and_misses_from_the_held_out_records():
    """the scoreboard's pass rates follow from the held-out records with its own scoring, and the knowledge base's
    misses of each design count exactly the fruits (S9: the pieces) that failed each scene"""
    from rdflib import URIRef
    import prep_kb
    vb = prep_kb._bench()
    board = json.loads((ROOT / "data/benchmark/scoreboard.json").read_text())["board"]
    g, q = graph(), avokb.questions()
    A = lambda p: URIRef(q["prefixes"]["avo"] + p)   # noqa: E731
    I = lambda n: URIRef(q["prefixes"]["inst"] + n)  # noqa: E731
    for key, b in board.items():
        rows = prep_kb.heldout(key)
        if not rows:
            pytest.skip(f"no held-out records for {key}")
        per, fails = {}, {}
        for r in rows:
            for sid, v in vb.score_fruit(r).items():
                if v is not None:
                    per.setdefault(sid, []).append(float(v))
                    if sid != "S9" and v is False:
                        fails[sid] = fails.get(sid, 0) + 1
            if r.get("truth", {}).get("peel_n"):
                fails["S9"] = fails.get("S9", 0) + r["truth"]["peel_n"] - r["truth"]["peel_ok"]
        for sid, s in b["scenes"].items():
            assert len(per[sid]) == s["n"] and round(sum(per[sid]) / len(per[sid]), 3) == s["pass_rate"], (key, sid)
        design = key.split("/", 1)[1]
        got = {}
        for m in g.objects(I("bench_" + design), A("hasDecisionMiss")):
            sid = str(next(g.objects(m, A("missInScene")))).rsplit("_", 1)[1]
            got[sid] = got.get(sid, 0) + int(next(g.objects(m, A("missCount"))))
        assert got == {k: v for k, v in fails.items() if v}, (design, got, fails)


def test_new_names_do_not_reuse_old_ones():
    """prep_kb.py and change_kb.py only add: none of their classes or properties (or inverses) has the name of one of
    build_kb.py's own or of the other module's"""
    import build_kb
    import change_kb
    import prep_kb
    added = [prep_kb, change_kb]
    add_c = {c[0] for m in added for c in m.CLASSES}
    old_c = {c[0] for c in build_kb.CLASSES} - add_c
    assert len(old_c) + sum(len(m.CLASSES) for m in added) == len(build_kb.CLASSES)
    add_p = [p[0] for m in added for p in m.OBJECT_PROPERTIES + m.DATA_PROPERTIES]
    assert len(add_p) == len(set(add_p))
    old_p = {p[0] for p in build_kb.OBJECT_PROPERTIES + build_kb.DATA_PROPERTIES} - set(add_p)
    assert not old_p & set(add_p)
    add_names = {p[0] for m in added for p in m.OBJECT_PROPERTIES}
    old_inv = {p[4] for p in build_kb.OBJECT_PROPERTIES if p[4] and p[0] not in add_names}
    inverses = [p[4] for m in added for p in m.OBJECT_PROPERTIES if p[4]]
    assert len(inverses) == len(set(inverses)) and not set(inverses) & (old_p | old_inv | set(add_p))
    for name in ("ScenarioScene", "Utterance", "RouteDecision", "Commitment", "ExperienceRecord", "Instrument"):
        assert name in old_c


def test_new_views_keep_the_old_views():
    """the explorer's views (explorer_kb.PrepViews) give every target of the old questions the meshes avokb.Views
    gives, and show a route by its final pieces"""
    rec = json.loads((avokb.BUILD / "answers.json").read_text())
    old, new = avokb.Views(), explorer_kb.PrepViews()
    targets = {c["target"] for a in rec["questions"] if int(a["id"][1:]) <= 22 for c in a["view"] if c.get("target")}
    assert len(targets) > 30
    for t in targets:
        assert old.meshes(t) == new.meshes(t), t
    doc = json.loads(PARTS.read_text())
    if doc.get("pieces"):
        got = set(new.meshes(avokb.questions()["prefixes"]["inst"] + "route_quarter"))
        assert got and all(k.split("/")[0] in ("seed", *(f"quarter_{i}_peeled" for i in range(1, 5))) for k in got)
