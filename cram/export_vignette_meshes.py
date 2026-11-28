"""Extra lab pieces of the avocado vignette (food/avocado_vignette.py) as light STL part meshes, added to the pieces of
cram/export_meshes.py in cram/meshes/<instance>/manifest.json (read-modify-write: existing pieces are kept as they are;
re-running replaces only the pieces below, so the script is idempotent).

Pieces (all in the asset frame, like the existing pieces, so the kitchen places them with the whole fruit's pose):
  quarter_1..quarter_4          the whole fruit (whole.usdc) cut by the first plane (manifest cut_plane_azimuth_deg,
                                normal n1 = cut_normal, half_a on +n1) and the perpendicular plane through the long axis
                                (normal n2 = (cos az, sin az, 0)); quarter_k has signs (n1, n2) = (+,+), (+,-), (-,+),
                                (-,-) for k = 1..4 (quarters 1, 2 = half_a's side). Parts: skin, three flesh bands,
                                endocarp; hollow at the seed (the seed is the existing piece 'seed').
  quarter_1_peeled..            the same without the skin (cuticle and stem button).
  half_b_slice_1..4             the torn half half_b (process/<scenario>/half_b.usdc) cut into 4 lengthwise slices, skin
                                on: planes with normal n2 at equal spacing over the half's extent along n2 (slice 1 at
                                the low end).
  half_a_slice_1..4             the same for the pitted half half_a_pitted (with its seed-coat remnant sheets).
Each part mesh is cut with manifold3d split_by_plane (closed parts get planar caps); a part that is not a closed
manifold (torn / carved meshes, the open seed-coat remnant) is cut with trimesh's plane slicing instead (capped when
watertight, open otherwise). Colours as export_meshes.py (skin: skin_colour(stage); seed coat: fixed mean testa
colour; others: the USD material's diffuse colour). Decimated after cutting to the same per-part face budgets.

Run: ~/Documents/LabAutomationTwin/env_cad/bin/python cram/export_vignette_meshes.py [assets/food/avocado_4] [ripe]
     [--sheet PNG]
"""

import argparse
import json
import math
import os
import sys

import fast_simplification
import manifold3d as m3
import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdShade

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from food.avocado import skin_colour  # noqa: E402

PARTS = {                                   # as cram/export_meshes.py
    "skin": ["/Food/Parts/Exocarp/Cuticle", "/Food/Parts/StemButton"],
    "flesh_outer": ["/Food/Parts/Mesocarp/OuterDarkGreenBand"],
    "flesh_middle": ["/Food/Parts/Mesocarp/MiddlePaleGreenBand"],
    "flesh_inner": ["/Food/Parts/Mesocarp/InnerYellowBand"],
    "endocarp": ["/Food/Parts/Endocarp"],
    "seed_coat": ["/Food/Parts/Seed/SeedCoat/OuterTesta"],
}
MAX_FACES = {"skin": 9000, "seed_coat": 5000}
FIXED_RGB = {"seed_coat": [0.42, 0.22, 0.12]}
FLESH = ["flesh_outer", "flesh_middle", "flesh_inner", "endocarp"]
SIGNS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]   # quarter_1..4: signs of (n1 . x, n2 . x); food/avocado_vignette.py k=0..3


def colour(prim):
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if mat:
        for c in Usd.PrimRange(mat.GetPrim()):
            if c.IsA(UsdShade.Shader):
                v = UsdShade.Shader(c).GetInput("diffuse_reflection_color")
                if v and v.Get() is not None:
                    return [float(x) for x in v.Get()]
    return None


def gather(st, roots):
    V, F, col, n = [], [], None, 0
    for r in roots:
        top = st.GetPrimAtPath(r)
        if not top or not top.IsActive():
            continue
        for p in Usd.PrimRange(top):
            if not p.IsA(UsdGeom.Mesh) or not p.IsActive():
                continue
            m = UsdGeom.Mesh(p)
            P = np.asarray(m.GetPointsAttr().Get(), float)
            f = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int64).reshape(-1, 3)
            M = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            P = P @ M[:3, :3] + M[3, :3]
            V.append(P)
            F.append(f + n)
            n += len(P)
            col = col or colour(p)
    if not V:
        return None, None, None
    return np.vstack(V), np.vstack(F), col


# %% cutting
class Part:
    """A part mesh that can be cut by planes: a manifold3d Manifold when the mesh is a closed manifold, else a trimesh
    (plane slicing, capped only when watertight)."""

    def __init__(self, V, F):
        mesh = m3.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32))
        mesh.merge()
        man = m3.Manifold(mesh)
        self.man = man if man.status() == m3.Error.NoError and not man.is_empty() else None
        self.tm = None if self.man is not None else trimesh.Trimesh(V, F, process=True)

    @classmethod
    def _wrap(cls, man=None, tm=None):
        p = cls.__new__(cls)
        p.man, p.tm = man, tm
        return p

    @property
    def method(self):
        return "manifold3d" if self.man is not None else "trimesh"

    def split(self, normal, offset):
        """(part on the +normal side of normal . x = offset, part on the - side)."""
        normal = np.asarray(normal, float)
        if self.man is not None:
            a, b = self.man.split_by_plane(normal.tolist(), float(offset))
            return Part._wrap(man=a), Part._wrap(man=b)
        o = normal * offset
        cap = bool(self.tm.is_watertight)
        out = []
        for s in (1, -1):
            try:
                t = self.tm.slice_plane(o, s * normal, cap=cap)
            except Exception:                                    # capping can fail on a nearly-open mesh
                t = self.tm.slice_plane(o, s * normal, cap=False)
            out.append(Part._wrap(tm=t if t is not None else trimesh.Trimesh()))
        return tuple(out)

    def arrays(self):
        if self.man is not None:
            m = self.man.to_mesh()
            return np.asarray(m.vert_properties)[:, :3].astype(float), np.asarray(m.tri_verts, np.int64)
        return np.asarray(self.tm.vertices, float), np.asarray(self.tm.faces, np.int64)


def decimate(V, F, target):
    """fast_simplification to the face budget, as export_meshes.py. (The decimated parts are not always watertight
    by trimesh's test -- neither are the existing pieces': the cuticle is a 15 um shell, and manifold3d's output has
    pinch vertices where a band touches a cut plane. They are visual / collision meshes.)"""
    if len(F) <= target:
        return V, F
    return fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), 1 - target / len(F))


def write_piece(out, piece, parts, cols, stage, extra):
    """Decimate and export a piece's part meshes; returns its manifest entry."""
    os.makedirs(os.path.join(out, piece), exist_ok=True)
    for f in os.listdir(os.path.join(out, piece)):            # idempotent: no stale parts from an earlier run
        if f.endswith(".stl"):
            os.remove(os.path.join(out, piece, f))
    rows, lo, hi = [], None, None
    for part, P in parts.items():
        V, F = P.arrays()
        if len(F) == 0:
            continue
        V, F = decimate(V, F, MAX_FACES.get(part, 4000))
        mesh = trimesh.Trimesh(V, F, process=False)
        f = os.path.join(out, piece, f"{part}.stl")
        mesh.export(f)
        col = [float(x) for x in skin_colour(stage)] if part == "skin" else FIXED_RGB.get(part, cols.get(part))
        rows.append(dict(part=part, file=os.path.relpath(f, out), rgb=col or [0.5, 0.5, 0.5], faces=len(mesh.faces)))
        lo = mesh.bounds[0] if lo is None else np.minimum(lo, mesh.bounds[0])
        hi = mesh.bounds[1] if hi is None else np.maximum(hi, mesh.bounds[1])
    entry = dict(parts=rows, bounds=[lo.tolist(), hi.tolist()])
    entry.update(extra)
    print(piece, [(r["part"], r["faces"]) for r in rows], np.round(np.asarray(hi) - np.asarray(lo), 3))
    return entry


def load_parts(path, names):
    st = Usd.Stage.Open(path)
    parts, cols = {}, {}
    for name in names:
        V, F, col = gather(st, PARTS[name])
        if V is None:
            continue
        parts[name], cols[name] = Part(V, F), col
    return parts, cols


# %% contact sheet
def contact_sheet(out, manifest, pieces, path, n1, n2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    light = np.array([0.4, -0.5, 0.8])
    light /= np.linalg.norm(light)
    az = manifest["cut_plane_azimuth_deg"]

    def meshes(piece, shift=np.zeros(3)):
        for r in manifest["pieces"][piece]["parts"]:
            m = trimesh.load(os.path.join(out, r["file"]), process=False)
            if len(m.faces) > 2500:
                V, F = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32),
                                                    1 - 2500 / len(m.faces))
                m = trimesh.Trimesh(V, F, process=False)
            yield m.vertices + shift, m.faces, np.asarray(r["rgb"], float)

    def draw(ax, items, title, elev=25, azim=None):
        allv, tris, fcs = [], [], []
        for V, F, rgb in items:
            tri = V[F]
            nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-15)
            sh = 0.35 + 0.65 * np.abs(nrm @ light)
            fcs.append(np.clip(rgb[None, :] * sh[:, None] * 1.25, 0, 1))
            tris.append(tri * 1e3)
            allv.append(V)
        # one collection per panel, so that the depth sort runs over all parts together
        ax.add_collection3d(Poly3DCollection(np.vstack(tris), facecolors=np.vstack(fcs), edgecolors="none"))
        A = np.vstack(allv) * 1e3
        c, r = (A.max(0) + A.min(0)) / 2, (A.max(0) - A.min(0)).max() / 2
        for s, f in zip("xyz", (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            f(c["xyz".index(s)] - r, c["xyz".index(s)] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=az + 40 if azim is None else azim)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8)

    names = [p for p in pieces]
    extra = ["exploded: quarters", "exploded: half_b slices", "exploded: half_a slices"]
    cols = 6
    rows = math.ceil((len(names) + len(extra)) / cols)
    fig = plt.figure(figsize=(cols * 2.4, rows * 2.6), dpi=110)
    def cam(piece):
        """Camera azimuth looking at the piece's cut faces."""
        e = manifest["pieces"][piece]
        if "signs" in e:
            d = e["signs"][0] * n1 + e["signs"][1] * n2         # from outside the quarter's wedge corner: its two
            d = -d + 0.35 * (-e["signs"][1] * n2)                # cut faces face -s1 n1 and -s2 n2
        else:
            d = -0.8 * n2 + (0.6 * n1 if e["derived_from"] == "half_b" else -0.6 * n1)
        return math.degrees(math.atan2(d[1], d[0]))

    for i, p in enumerate(names):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        draw(ax, list(meshes(p)), p, elev=20, azim=cam(p))
    i = len(names)
    ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
    items = []
    for k, (s1, s2) in enumerate(SIGNS):
        items += list(meshes(f"quarter_{k + 1}", 0.012 * (s1 * n1 + s2 * n2)))
    draw(ax, items, extra[0], elev=60)
    for j, h in enumerate(("half_b", "half_a")):
        ax = fig.add_subplot(rows, cols, i + 2 + j, projection="3d")
        items = []
        for k in range(4):
            items += list(meshes(f"{h}_slice_{k + 1}", 0.008 * (k - 1.5) * n2))
        draw(ax, items, extra[1 + j], elev=60)
    fig.suptitle(f"{manifest['instance']}: vignette pieces (asset frame, mm; cut plane az {az:.0f} deg)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    print("contact sheet", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance", nargs="?", default=os.path.join(ROOT, "assets", "food", "avocado_4"))
    ap.add_argument("scenario", nargs="?", default="ripe")
    ap.add_argument("--sheet", default=None, help="write a PNG contact sheet of the new pieces here")
    a = ap.parse_args()
    inst = os.path.abspath(a.instance)
    name = os.path.basename(inst)
    out = os.path.join(ROOT, "cram", "meshes", name)
    mpath = os.path.join(out, "manifest.json")
    manifest = json.load(open(mpath))                         # written by cram/export_meshes.py
    rec = json.load(open(os.path.join(inst, "instance.json")))
    stage = rec["hidden_params"]["ripeness_stage"]
    run = os.path.join(inst, "process", a.scenario)
    az = math.radians(manifest["cut_plane_azimuth_deg"])
    n1 = np.array([math.sin(az), -math.cos(az), 0.0])         # = manifest cut_normal (half_a on +n1)
    assert np.allclose(n1, manifest["cut_normal"])
    n2 = np.array([math.cos(az), math.sin(az), 0.0])          # second plane (azimuth + 90 deg) normal
    new = {}

    # quarters of the whole fruit
    parts, cols = load_parts(os.path.join(inst, "whole.usdc"), ["skin"] + FLESH)
    halves = {name_: dict(zip((1, -1), P.split(n1, 0.0))) for name_, P in parts.items()}
    for k, (s1, s2) in enumerate(SIGNS):
        q = {pn: dict(zip((1, -1), halves[pn][s1].split(n2, 0.0)))[s2] for pn in parts}
        meta = dict(derived_from="whole", signs=[s1, s2], plane_normals=[n1.tolist(), n2.tolist()],
                    method={pn: parts[pn].method for pn in parts}, vignette=True)
        new[f"quarter_{k + 1}"] = write_piece(out, f"quarter_{k + 1}", q, cols, stage, meta)
        new[f"quarter_{k + 1}_peeled"] = write_piece(out, f"quarter_{k + 1}_peeled",
                                                     {pn: q[pn] for pn in FLESH if pn in q}, cols, stage,
                                                     dict(meta, peeled=True))
    # lengthwise slices of the torn half and of the pitted half
    for src, usd, names in (("half_b", "half_b.usdc", ["skin"] + FLESH),
                            ("half_a_pitted", "half_a_pitted.usdc", ["skin"] + FLESH + ["seed_coat"])):
        parts, cols = load_parts(os.path.join(run, usd), names)
        sV, _ = parts["skin"].arrays()
        d = sV @ n2
        lo, hi = float(d.min()), float(d.max())
        cuts = [lo + (hi - lo) * j / 4 for j in (1, 2, 3)]
        tag = "half_b" if src == "half_b" else "half_a"
        rest = dict(parts)
        for j in range(4):
            if j < 3:
                pieces_ = {pn: P.split(n2, cuts[j]) for pn, P in rest.items()}
                sl = {pn: v[1] for pn, v in pieces_.items()}       # below the cut
                rest = {pn: v[0] for pn, v in pieces_.items()}
            else:
                sl = rest
            meta = dict(derived_from=src, slice_index=j + 1, slice_normal=n2.tolist(),
                        slice_range=[lo if j == 0 else cuts[j - 1], hi if j == 3 else cuts[j]],
                        method={pn: parts[pn].method for pn in parts}, vignette=True)
            new[f"{tag}_slice_{j + 1}"] = write_piece(out, f"{tag}_slice_{j + 1}", sl, cols, stage, meta)

    manifest = json.load(open(mpath))                         # re-read just before writing (read-modify-write)
    manifest["pieces"].update(new)
    tmp = mpath + ".tmp"
    json.dump(manifest, open(tmp, "w"), indent=1)
    os.replace(tmp, mpath)
    print("added", len(new), "pieces to", mpath)
    if a.sheet:
        try:
            contact_sheet(out, manifest, list(new), a.sheet, n1, n2)
        except Exception as e:                                # offscreen rendering is optional
            print("contact sheet skipped:", e)


if __name__ == "__main__":
    main()
