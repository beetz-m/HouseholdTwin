"""
The explorer's 3D parts: one GLB per part node of the twin instance (food/avocado.py Avocado(seed=4).parts(), built by
food/partgraph.py PartGraph), in three states, cut with the twin's own exact plane split (PartGraph.cut, manifold3d,
capped faces):

  whole     every part as built
  halves    twisted apart: the flesh cut lengthwise (plane x = 0 through the long axis), side a (+x) and side b (-x);
            the seed (with its coat and embryo) stays whole in side b, as after the twist
  quarter   the +x,+y quadrant removed (the botanical cutaway): side b whole plus side a cut again at y = 0, its -y side

Resolutions are lowered for the browser (surfaces of revolution 110 x 104, pebbled 130 x 140, seed 40, bands 48 x 96);
the A-box's masses and volumes stay those of the full-resolution twin (instance.json). Colours: skin and flesh bands
from the twin's ripeness colour models at the instance's stage (ashton2006), the other tissues from avocado.TISSUES.

Writes build/web/meshes/<state>/<key>.glb, build/web/meshes/lenticels.json and build/web/parts.json.

The preparation's pieces (export_pieces): the kitchen's piece meshes (cram/meshes/avocado_4/manifest.json, written by
cram/export_meshes.py and cram/export_vignette_meshes.py: halves, pitted halves, the seed, quarters, peeled quarters,
slices; one STL per tissue: skin, three flesh bands, endocarp, seed coat) as GLB with their colours, decimated to half
their faces when fast_simplification is there, under build/web/meshes/pieces/<piece>/<tissue>.glb, and laid out on one
board (parts.json "pieces", "board"): front row the halving pieces, cut faces to the viewer; middle row the quarters
and the peeled quarters, each set drawn apart round its axis; back row the slices of the two halves, fanned out. The
kitchen's pieces are in the same asset frame as the part graph; the board only moves and turns them (no scaling).

    ~/Documents/LabAutomationTwin/env_cad/bin/python avocado_explorer/export_meshes.py   (needs manifold3d, shapely)
    ... export_meshes.py --pieces        only the pieces (keeps the part meshes; needs trimesh)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from food import meshlib as ML  # noqa: E402
from food.avocado import TISSUES, Avocado, flesh_band_colours, skin_colour  # noqa: E402
from food.partgraph import PartGraph  # noqa: E402

OUT = HERE / "build/web"
INSTANCE = "avocado_4"
TISSUE_OF = {"strand": "vascular_strand", "cotyledon_1": "cotyledon", "cotyledon_2": "cotyledon",
             "plumule": "embryonic_axis", "hypocotyl": "embryonic_axis", "radicle": "embryonic_axis",
             "stem_button": "skin_parenchyma"}


class LightAvocado(Avocado):
    """the twin's geometry at browser resolution (same definitions, fewer vertices)"""

    def surf(self, mer, pebbled=False, n_mer=None, n_theta=None):
        return super().surf(mer, pebbled, n_mer=130 if pebbled else 110, n_theta=140 if pebbled else 104)

    def seed_mesh(self, grow=0.0, n=40):
        return super().seed_mesh(grow, n=40)

    def band_mesh(self, f):
        def r_of(d):
            _, i = self._dtree.query(d)
            return self._r_seed[i] + f * (self._r_skin[i] - self._r_seed[i])
        return ML.radial_surface(self.seed_c, r_of, 48, 96)


def colours(avo) -> dict[str, tuple]:
    st = avo.p["ripeness_stage"]
    c = {t["name"]: tuple(t["colour"]) for t in TISSUES}
    skin = tuple(np.clip(skin_colour(st), 0, 1))
    for k in ("cuticle", "epidermis"):
        c[k] = skin
    fo, fm, fi = (tuple(np.clip(x, 0, 1)) for x in flesh_band_colours(st))
    c.update(flesh_outer=fo, flesh_middle=fm, flesh_inner=fi)
    return c


def glb(mesh, rgb, path: Path, cap=None):
    import trimesh
    m = mesh.copy()
    col = np.tile(np.r_[np.asarray(rgb) * 255, 255].astype(np.uint8), (len(m.faces), 1))
    if cap is not None and cap.any():                       # cut faces a little lighter: the section reads as a face
        col[cap, :3] = np.clip(col[cap, :3].astype(int) + 18, 0, 255).astype(np.uint8)
    m.visual = trimesh.visual.ColorVisuals(m, face_colors=col)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(m)))
    return path.stat().st_size


def main():
    import shutil
    shutil.rmtree(OUT / "meshes", ignore_errors=True)       # no stale files from an earlier export
    inst = json.loads((ROOT / f"assets/food/{INSTANCE}/instance.json").read_text())
    avo = LightAvocado(seed=inst["seed"])
    parts = avo.parts()
    g = PartGraph("avocado", avo, parts, TISSUES).build()
    col = colours(avo)
    key_of = {p.path: p.key for p in parts}
    size, doc = 0, {}
    a, b = g.cut((0, 0, 0), (1, 0, 0))                     # halves: a = +x, b = -x
    for p in parts:
        rec = dict(key=p.key, path=p.path, cls=p.cls.split(":")[1], doc=p.doc, observability=p.observability,
                   parent=key_of.get(p.path.rsplit("/", 1)[0]) if "/" in p.path else "fruit",
                   mass_g=inst["parts"].get(p.path, {}).get("mass_g"), meshes={})
        m = g.meshes.get(p.path)
        if m is not None:
            rgb = col.get(TISSUE_OF.get(p.key, TISSUE_OF.get(p.key.split("_")[0], p.key)), (0.7, 0.7, 0.6))
            rec["colour"] = "#%02x%02x%02x" % tuple(int(round(x * 255)) for x in rgb)
            size += glb(m, rgb, OUT / f"meshes/whole/{p.key}.glb")
            rec["meshes"]["whole"] = f"meshes/whole/{p.key}.glb"
            halves = []
            seed = p.path.startswith("Seed/")                # twisted apart, the seed stays whole in one half
            for side, d in (("a", a), ("b", b)):
                if p.path in d and not (seed and side == "a"):   # the -x cut side is also the quarter's base
                    s, cap = d[p.path]
                    size += glb(s, rgb, OUT / f"meshes/half_{side}/{p.key}.glb", cap)
                if seed:
                    halves.append(f"meshes/whole/{p.key}.glb" if side == "b" else None)
                else:
                    halves.append(f"meshes/half_{side}/{p.key}.glb" if p.path in d else None)
            rec["meshes"]["halves"] = halves
            quarter = []
            if p.path in b:                                 # -x half complete
                quarter.append(f"meshes/half_b/{p.key}.glb")
            if p.path in a:                                 # +x half, its -y side
                s, cap = a[p.path]
                res = PartGraph._split_manifold(s, np.zeros(3), np.array([0.0, 1.0, 0.0]))
                if res is None:
                    res, _ok = PartGraph._slice(s, np.zeros(3), np.array([0.0, 1.0, 0.0]))
                if res[1] is not None:
                    s2, cap2 = res[1]
                    size += glb(s2, rgb, OUT / f"meshes/quarter/{p.key}.glb", cap2)
                    quarter.append(f"meshes/quarter/{p.key}.glb")
            rec["meshes"]["quarter"] = quarter
            rec["faces"] = int(len(m.faces))
        elif p.path in g.points:
            pts, r = g.points[p.path]
            (OUT / "meshes").mkdir(parents=True, exist_ok=True)
            (OUT / "meshes/lenticels.json").write_text(json.dumps(dict(points=np.round(pts, 5).tolist(), radius=float(r[0]))))
            rec["points"] = "meshes/lenticels.json"
            rec["colour"] = "#c9c6b4"
        doc[p.key] = rec
    bb = np.array([g.meshes[p.path].bounds for p in parts if g.meshes.get(p.path) is not None])
    meta = dict(instance=INSTANCE, ripeness_stage=round(float(avo.p["ripeness_stage"]), 2),
                mass_g=round(inst["whole"]["mass_g"], 1), length_mm=round(avo.L * 1e3, 1), diameter_mm=round(avo.D * 1e3, 1),
                bounds=[bb[:, 0].min(0).round(4).tolist(), bb[:, 1].max(0).round(4).tolist()],
                cut_failures=g.cut_failures, bytes=size, parts=doc)
    (OUT / "parts.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(doc)} parts, {sum(1 for d in doc.values() if d['meshes'])} with meshes, {size / 1e6:.1f} MB, "
          f"cut failures {g.cut_failures}")


PIECES_SRC = ROOT / "cram/meshes" / INSTANCE
HALVING_ROW = ["whole", "half_a", "half_b", "half_b_clean", "half_a_pitted", "half_a_pitted_clean", "seed"]
ROWS = [("halving: halves, pitted halves, seed", 0.0), ("quartering: quarters | peeled quarters", 0.17),
        ("slicing: slices of the pitted half | of the torn half", 0.34)]


def _rz(theta, about=(0.0, 0.0)):
    c, s = np.cos(theta), np.sin(theta)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    M[:2, 3] = np.asarray(about) - M[:2, :2] @ np.asarray(about)
    return M


def _t(x, y, z=0.0):
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def board_layout(man) -> dict[str, np.ndarray]:
    """piece -> 4x4 placement on the board (asset frame, z up, the viewer at -y)"""
    P = man["pieces"]
    n1 = np.asarray(man["cut_normal"], float)[:2]
    n2 = np.array([-n1[1], n1[0]])
    ang = lambda v: float(np.arctan2(v[1], v[0]))   # noqa: E731
    z0 = -float(P["whole"]["bounds"][0][2])          # the fruit's lowest point on the board
    centre = lambda k: np.mean(np.asarray(P[k]["bounds"])[:, :2], axis=0)   # noqa: E731
    face = {"half_a": -n1, "half_b": n1}             # each half's cut face (half_a lies on +n1)
    out = {}
    for i, k in enumerate(HALVING_ROW):              # front row: each piece at its cell, a half's cut face to the viewer
        if k not in P:
            continue
        x = -0.27 + 0.09 * i
        side = "half_a" if k.startswith("half_a") else "half_b" if k.startswith("half_b") else None
        th = -np.pi / 2 - ang(face[side]) if side else 0.0
        c = centre(k)
        out[k] = _t(x, ROWS[0][1], z0) @ _rz(th) @ _t(-c[0], -c[1])
    for j, (suffix, x) in enumerate((("", -0.11), ("_peeled", 0.11))):   # middle row: quarters drawn apart
        th = np.pi / 4 - ang(n1)
        for q, (s1, s2) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)), 1):
            k = f"quarter_{q}{suffix}"
            if k not in P:
                continue
            d = s1 * n1 + s2 * n2
            d = _rz(th)[:2, :2] @ (d / np.linalg.norm(d)) * 0.012
            out[k] = _t(x + d[0], ROWS[1][1] + d[1], z0) @ _rz(th)
    for half, src, x in (("half_a", "half_a_pitted", -0.11), ("half_b", "half_b", 0.11)):   # back row: the slices
        th = -np.pi / 2 - ang(face[half])
        c = centre(src)
        n2r = _rz(th)[:2, :2] @ n2
        for i in range(1, 5):
            k = f"{half}_slice_{i}"
            if k in P:
                g = n2r * (i - 2.5) * 0.012
                out[k] = _t(x + g[0], ROWS[2][1] + g[1], z0) @ _rz(th) @ _t(-c[0], -c[1])
    return out


def export_pieces():
    """the kitchen's piece meshes for the explorer's board (see the module docstring); skipped without the source"""
    import shutil

    import trimesh
    man_f = PIECES_SRC / "manifest.json"
    pj = OUT / "parts.json"
    if not man_f.exists() or not pj.exists():
        print(f"pieces: skipped ({man_f if not man_f.exists() else pj} missing)")
        return
    try:
        import fast_simplification
    except ImportError:
        fast_simplification = None
    man = json.loads(man_f.read_text())
    shutil.rmtree(OUT / "meshes/pieces", ignore_errors=True)
    lay = board_layout(man)
    pieces, size = {}, 0
    for name, rec in man["pieces"].items():
        if name not in lay:
            continue
        tissues = {}
        for part in rec["parts"]:
            m = trimesh.load(PIECES_SRC / part["file"], force="mesh")
            if fast_simplification is not None and len(m.faces) > 1200:
                v, f = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32), 0.5)
                m = trimesh.Trimesh(v, f, process=True)
            m = trimesh.graph.smooth_shade(m, angle=np.radians(40))   # sharp cut edges stay sharp
            rgb = np.clip(np.asarray(part["rgb"], float), 0, 1)
            m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile(np.r_[rgb * 255, 255].astype(np.uint8),
                                                                            (len(m.vertices), 1)))
            f = OUT / f"meshes/pieces/{name}/{part['part']}.glb"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(m)))
            size += f.stat().st_size
            tissues[part["part"]] = dict(file=f"meshes/pieces/{name}/{part['part']}.glb", faces=int(len(m.faces)),
                                         colour="#%02x%02x%02x" % tuple(int(round(x * 255)) for x in rgb))
        pieces[name] = dict(label=name.replace("_", " "), tissues=tissues, derived_from=rec.get("derived_from"),
                            peeled=bool(rec.get("peeled")), matrix=lay[name].T.flatten().round(6).tolist())
    doc = json.loads(pj.read_text())
    doc["pieces"] = pieces
    doc["board"] = dict(source=f"cram/meshes/{INSTANCE}/manifest.json", stage=round(float(man["stage"]), 2),
                        rows=[dict(text=t, xyz=[-0.33, y, 0.0]) for t, y in ROWS], bytes=size)
    pj.write_text(json.dumps(doc, indent=1))
    print(f"pieces: {len(pieces)} pieces, {sum(len(p['tissues']) for p in pieces.values())} tissue meshes, "
          f"{size / 1e6:.1f} MB{'' if fast_simplification else ' (not decimated: no fast_simplification)'}")


if __name__ == "__main__":
    if "--pieces" not in sys.argv:
        main()
    export_pieces()
