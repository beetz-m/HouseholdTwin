"""
cram/appearance.py: the textured glTF files load with their material and texture coordinates, the textures tile, the
window panes become glass, the knife splits into handle and blade, and a staged bundle gets its lighting.

    ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros tests/test_appearance.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cram"))
trimesh = pytest.importorskip("trimesh")
import appearance as A  # noqa: E402


@pytest.fixture()
def build(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "BUILD", tmp_path)
    return tmp_path


def test_spectral_noise_tiles():
    n = A.spectral(64, 1.5, 3)
    assert n.min() == 0 and n.max() == pytest.approx(1)
    # periodic: the jump across the tile edge is like any neighbour step
    assert np.abs(n[:, 0] - n[:, -1]).mean() < 3 * np.abs(np.diff(n, axis=1)).mean()


def test_gltf_with_shared_textures(build):
    box = trimesh.creation.box(extents=(0.6, 0.4, 0.04))
    p = A.cached("kitchen", "test-box", lambda path: A.write_gltf(path, [(box, "oak_worktop")]))
    doc = json.loads(p.read_text())
    assert {i["uri"] for i in doc["images"]} == {"oak_worktop_albedo.jpg", "oak_worktop_orm.jpg", "oak_worktop_normal.jpg"}
    for i in doc["images"]:
        assert (p.parent / i["uri"]).exists()
    scene = trimesh.load_scene(p)
    m = list(scene.geometry.values())[0]
    assert len(m.faces) == 12 and m.visual.uv is not None
    # metric UVs: a 0.6 m edge spans half a 1.2 m oak tile
    assert np.ptp(m.visual.uv[:, 0]) == pytest.approx(0.5, abs=1e-3) or np.ptp(m.visual.uv[:, 1]) == pytest.approx(0.5, abs=1e-3)


def test_window_panes_are_glass_and_knife_splits():
    pane = trimesh.creation.box(extents=(1.6, 0.01, 2.6))
    frame = trimesh.creation.box(extents=(0.05, 0.08, 2.6))
    frame.apply_translation((0.9, 0, 0))
    prims = A.window_prims(trimesh.util.concatenate([pane, frame]))
    assert [m for _, m in prims] == ["glass", "aluminium"]          # frames aluminium since 3e419b1 (photos of the apartment)
    assert len(prims[0][0].faces) == 4                         # the pane's two large faces, front and back
    knife = trimesh.creation.box(extents=(0.37, 0.01, 0.03))
    names = [m for _, m in A.knife_prims(knife)]
    assert names == ["black_plastic", "steel_polished"]


def test_stage_bundle_writes_lighting(build, tmp_path):
    d = tmp_path / "bundle"
    d.mkdir()
    (d / "scene.json").write_text(json.dumps({"name": "x"}))
    A.stage_bundle(d)
    doc = json.loads((d / "scene.json").read_text())
    assert doc["rendering"]["environment"] == "lighting.json" and doc["background"] == "sky.jpg"
    light = json.loads((d / "lighting.json").read_text())
    assert light["sun"]["intensity"] > np.pi * sum(p["intensity"] * p["width"] * p["height"] for p in light["panels"]) \
        / ((A.KITCHEN_BOUNDS[1][0] - A.KITCHEN_BOUNDS[0][0]) * (A.KITCHEN_BOUNDS[1][1] - A.KITCHEN_BOUNDS[0][1]))
    assert (d / "sky.jpg").exists()
