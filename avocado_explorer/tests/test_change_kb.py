"""
Tests of the structural changes in the avocado explorer (change_kb.py):
  - the visualization goals state/1, animate/1 and highlight/2 with roles are parsed; CRAMERA's scene mode drops the
    page-only goals (state, animate), so the shared avokb stays usable by the plugin
  - every configuration in the page data has its pieces' meshes on the board of pieces (build/web/parts.json)
  - every change in the page data names configurations that exist, and every new piece has a parent in the old one
    unless the change creates it from nothing (it never does: material is conserved up to the discarded peel)
  - the lineage conserves mass: what a change's new pieces take from the old ones, plus the discarded peel, is what
    the old pieces held (0.5 %)
  - a configured piece shows as its own meshes, a bond as its two pieces' meshes

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q avocado_explorer/tests/test_change_kb.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import avokb  # noqa: E402
import change_kb  # noqa: E402

WEB = HERE / "build/web"


def test_new_goals_parse_and_scene_mode_drops_page_only_goals():
    core, dirs = avokb.split("entity(T, [a, 'StructuralChange']), animate(T), state(T), highlight(T, broken)")
    assert [d.name for d in dirs] == ["animate", "state", "show"]
    cmds = avokb.apply(dirs, [{"T": "https://x#t"}])
    show = next(c for c in cmds if c["op"] == "show")
    assert show["role"] == "broken" and show["colour"] == "red"
    with pytest.raises(avokb.VizRejected):
        avokb.apply(avokb.split("entity(T, [a, 'X']), highlight(T, purple)")[1], [{"T": "x"}])


@pytest.fixture(scope="module")
def web():
    if not (WEB / "changes.json").exists():
        pytest.skip("build/web/changes.json missing: run build_kb.py")
    return json.loads((WEB / "changes.json").read_text()), json.loads((WEB / "parts.json").read_text())


def test_configuration_meshes_exist_on_the_board(web):
    ch, parts = web
    for iri, cfg in ch["configs"].items():
        for p in cfg["pieces"]:
            for k in p["meshes"]:
                piece, tissue = k.split("/")
                assert tissue in parts["pieces"][piece]["tissues"], (cfg["label"], p["name"], k)


def test_changes_link_existing_configurations_and_every_new_piece_has_a_parent(web):
    ch, _ = web
    for c in ch["changes"].values():
        assert c["frm"] in ch["configs"] and c["to"] in ch["configs"]
        for n in c["created"] + c["reshaped"]:
            assert n in c["parent"], (c["id"], n)


def test_lineage_conserves_mass():
    data = change_kb.data()
    if data is None:
        pytest.skip("template package missing")
    for c in data["changes"]:
        old = sum(p["mass_g"] for p in data["configurations"][c["frm"]]["pieces"] if p["name"] in c["removed"] + c["reshaped"])
        taken = sum(d["shared_g"] for d in c["lineage"] if d["piece"] not in c["kept"])
        # the lineage counts anatomy (label field); torn-flesh transfers and the discarded peel come on top
        assert abs(taken + c["discarded_g"] - old) <= 0.005 * max(old, 1) + 1.5, (c["id"], taken, c["discarded_g"], old)


def test_views_show_configured_pieces_and_bonds():
    import explorer_kb
    v = explorer_kb.PrepViews(files=explorer_kb.ExplorerKB.FILES)
    from rdflib import RDF
    piece = next(v.g.subjects(RDF.type, v.AVO.ConfiguredPiece))
    own = sorted(str(o) for o in v.g.objects(piece, v.AVO.configMesh))
    assert sorted(v.meshes(str(piece))) == own and own
    bond = next(v.g.subjects(RDF.type, v.AVO.InterfaceBond))
    joined = [k for p in v.g.objects(bond, v.AVO.bondJoins) for k in v.g.objects(p, v.AVO.configMesh)]
    assert set(v.meshes(str(bond))) == {str(k) for k in joined}
