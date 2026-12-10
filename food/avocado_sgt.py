"""Avocado scene-graph template (SGT): one avocado, in any preparation state, as a scene graph that robot simulators
can run, with the physics parameters the manipulation actions need, its rendering, and the causal and intentional
structure of preparing it.

Why a template and not an asset. The twin already has one fruit's anatomy (food/avocado.py), its process laws
(food/avocado_process.py, food/avocado_vignette.py), piece meshes for every state of the vignette
(cram/meshes/<instance>/) and production renders of some states (assets/food/<instance>/process/*.usdc). What was
missing is the thing that ties them together for a simulator: given an instance (a register draw) and a state (the
L3 fluent set), which bodies exist, what they weigh, how they collide and comply, which bonds hold them together and
how strong those bonds are, which action tokens are enabled and what each does, and which parts are food and which
are remnants that must not be served.

The template is a hybrid automaton, and it says so (no simulator in use, PhysX or MuJoCo, fractures fruit flesh):
  mode       the configuration of pieces and bonds, a function of the L3 fluent set S (configuration(S));
  flow       contact dynamics of the current pieces, computed by the simulator from the parameters below
             (mass, inertia, convex collision compound, friction and contact compliance per surface class);
  guards     (a) CONTACT tokens: a bond breaks in the simulator when its load exceeds its capacity (twist apart,
             lift a quarter, lever the seed out); capacities come from the process laws; (b) EVENT tokens: cuts,
             peeling and scraping are not contact-resolved; the simulator executes the tool motion, and the law
             decides the outcome from the token's parameters (coverage, force limit, feedback policy);
  resets     the L3 axiom branch the law selected (food/avocado_process ProcessOutcome.outcome -> AX branch), which
             gives the next fluent set and so the next configuration.
The fluents, the preconditions and the branches are the L3 action axioms themselves
(okf/cram/L3-logical-axiomatization/scripts/avocado_axioms_eval.py AXIOMS): the template does not restate them.

Physics comes from the twin's anatomy, not from the piece meshes: the exported meshes are surfaces for rendering
(the 'seed' piece is only its coat, 0.4 cm3; skin shells are open or capped inconsistently), so masses, centres of
mass and inertias are integrated over the anatomical label field (food/avocado.py tissue_of, 1 mm voxels, tissue
densities of food/avocado.py TISSUES), region by region, and collision compounds are convex hulls of k-means cells of
the same voxels (k-means cells are convex, so the hulls do not overlap; a pitted half's cavity stays empty).

Every constant introduced here is in SGT_PARAMS = {key: (value, unit, status, note)} with the register's statuses
plus METHOD (a numerical choice, not a claim about avocados). Nothing new is SOURCED.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_process as PRC
from food import avocado_materials as MAT  # noqa: E402
from food import avocado_vignette as V  # noqa: E402
from food import end_effector as EE  # noqa: E402
from food import params as PR  # noqa: E402
from food.avocado import TI, TISSUES, Avocado, flesh_E_MPa, penetrometer_force  # noqa: E402

L3_SCRIPTS = Path(os.environ.get("AVOCADO_L3", Path.home() / "ResearchSpace/foundation/okf/cram/"
                                 "L3-logical-axiomatization/scripts"))
ONT = "https://aicor.knowledge/okf/cram/avocado-"          # module IRI stem (tools/module_check.py export)

A = PR.AVOCADO
SGT_PARAMS = {
    # surfaces: friction against a rubber-like pad (Coulomb), per surface class
    "mu_skin": (None, "1", "SOURCED-VERIFY/ILLUSTRATIVE", "the instance's friction_skin_rubber (register)"),
    "mu_flesh_cut": (0.30, "1", "ILLUSTRATIVE", "wet, oily cut flesh against rubber; GAP: no measurement held"),
    "mu_seed_coat": (0.35, "1", "ILLUSTRATIVE", "dry papery testa; GAP"),
    "mu_seed_core": (0.20, "1", "ILLUSTRATIVE", "wet cotyledon surface after the testa came off; GAP"),
    # contact compliance (rigid-body simulators: a linear spring-damper at the contact)
    "pad_radius_mm": (10.0, "mm", "ILLUSTRATIVE", "radius of a rounded finger pad pressing a cut face (Hertz)"),
    "ref_indentation_mm": (1.0, "mm", "METHOD", "indentation at which the Hertz law is linearised"),
    "contact_damping_ratio": (1.0, "1", "ILLUSTRATIVE", "of critical, per contact: soft tissue is lossy (and a "
                              "critically damped contact is what a 1 ms rigid-body step can carry stably); GAP"),
    "seed_contact_stiffness": (2.0e5, "N/m", "ILLUSTRATIVE", "the seed is near-rigid next to the flesh"),
    # bonds the robot breaks by loading them in the simulator
    "seed_side_asymmetry": (0.5, "1", "ILLUSTRATIVE",
                            "the seed-half_a interface is this much stronger than the seed-half_b one, so a twist "
                            "releases half_b and half_a keeps the seed (the process law's convention)"),
    "bond_force_from_torque": ("F = T / r_arm", "N", "DERIVED", "pull-off capacity of a bond from its torque "
                               "capacity at the interface's mean lever arm (seed_interface)"),
    # numerical choices
    "partial_cut_deg": (300.0, "deg", "ILLUSTRATIVE", "coverage of a partly scored / partly quartered fruit in the "
                        "template's state (the law gives each run its own; this is a representative stall)"),
    "voxel_mm": (1.0, "mm", "METHOD", "label-field voxel size for mass properties"),
    "hulls_per_100g": (8, "1", "METHOD", "initial convex cells per 100 g of piece (2..24), then split to fit"),
    "hull_penetration_mm": (0.5, "mm", "METHOD", "a convex cell is split while its hull reaches deeper than this into "
                            "voxels that are not the piece's (another piece, the seed's cavity)"),
}

GROUPS = {
    "skin": ["cuticle", "epidermis", "hypodermis", "skin_parenchyma", "stone_cell_layer"],
    "flesh": ["flesh_outer", "flesh_middle", "flesh_inner", "vascular_strand"],
    "endocarp": ["endocarp"],
    "testa": ["outer_testa", "inner_testa"],
    "seed_core": ["cotyledon", "embryonic_axis"],
}
EDIBLE = ("flesh", "endocarp")                             # the endocarp is a few cell rows on the flesh (cs42)
REMNANT = {"skin": "InedibleSkin", "testa": "SeedCoatRemnant", "seed_core": "Seed"}
SURFACE = {"skin": "skin", "flesh": "flesh_cut", "endocarp": "flesh_cut", "testa": "seed_coat", "seed_core": "seed_core"}


def _status_of(key):
    return A[key][2] if key in A else SGT_PARAMS[key][2]


# ===================================================================================================== the instance
@dataclass
class Instance:
    """One avocado: the register draw (hidden truth), its anatomy model and its exported piece meshes."""
    name: str
    avo: Avocado
    stage: float
    plane: PRC.CutPlane
    n1: np.ndarray                       # first cut-plane normal (half_a on +n1)
    n2: np.ndarray                       # second plane / slice normal
    meshes: dict                         # manifest of cram/meshes/<name>/
    mesh_dir: Path
    production: Path                     # assets/food/<name>/process/<scenario>
    mass_record_g: float                 # instance.json whole mass (from the part graph's meshes)
    rec: dict = field(repr=False, default_factory=dict)

    @property
    def params(self):
        return self.avo.p


@lru_cache(maxsize=4)
def load_instance(name="avocado_4", scenario="ripe"):
    rec = json.load(open(ROOT / "assets/food" / name / "instance.json"))
    hp = {k: v for k, v in rec["hidden_params"].items() if not k.startswith("_")}
    avo = Avocado(rec.get("seed", 0), overrides=hp)
    man = json.load(open(ROOT / "cram/meshes" / name / "manifest.json"))
    plane = PRC.CutPlane(rec["cuts"]["half_a"]["plane_azimuth_deg"], 360.0)
    n1 = np.asarray(man["cut_normal"], float)
    n2 = np.array([-n1[1], n1[0], 0.0])
    return Instance(name, avo, float(hp["ripeness_stage"]), plane, n1, n2, man, ROOT / "cram/meshes" / name,
                    ROOT / "assets/food" / name / "process" / scenario, rec["whole"]["mass_g"], rec)


@lru_cache(maxsize=4)
def label_grid(name="avocado_4", h_mm=None):
    """Voxel centres inside the fruit, their tissue labels and densities (food/avocado.py tissue_of)."""
    inst = load_instance(name)
    h = (h_mm or SGT_PARAMS["voxel_mm"][0]) * 1e-3
    lo, hi = inst.avo.bbox()
    ax = [np.arange(lo[i] + h / 2, hi[i], h) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    lab = inst.avo.label(P)
    keep = lab > 0
    P, lab = P[keep], lab[keep]
    dens = np.array([0.0] + [t["density"] for t in TISSUES])[lab]
    name_of = {i + 1: t["name"] for i, t in enumerate(TISSUES)}
    group = np.empty(len(lab), object)
    for g, names in GROUPS.items():
        for n in names:
            group[lab == TI[n]] = g
    group[group == None] = "flesh"                        # noqa: E711 - any unlisted tissue counts as flesh
    group = group.astype(str)
    shell = (group == "testa") & (inst.avo.seed_e(P) >= 1)  # the coat round the seed (not the sheet between the
    return dict(P=P, lab=lab, rho=dens, group=group, testa_shell=shell, dv=h ** 3, h=h, name_of=name_of)  # cotyledons)


# ================================================================================================ pieces and regions
@dataclass
class Piece:
    """A rigid body of the current configuration."""
    name: str                            # L3 piece name (Avocado, HalfA, HalfB, Seed, Q1..Q4, HalfA_Slice1 ..)
    region: dict                         # how to select its voxels: side, quarter, slice, with_seed, testa, peeled
    meshes: list                         # [(manifest piece, [parts kept])]
    production: str = None               # production usdc of the state, if one exists
    fluents: list = field(default_factory=list)       # the L3 fluents about this piece (for its intent)


@dataclass
class Bond:
    """A bond the simulator holds as a breakable fixed joint (ontology: avocado-force-dynamics Bonded)."""
    name: str
    body0: str
    body1: str
    kind: str                            # SeedFleshBond | BridgeBond | QuarterSeedBond
    torque_cap_Nm: float
    force_cap_N: float
    breaks_by: str                       # the token whose load breaks it
    law: str
    branch_on_break: str                 # the L3 branch taken when it breaks (decided by the hidden truth)


def _side_mask(G, inst, side):
    s1 = G["P"] @ inst.n1
    return s1 > 0 if side == "a" else s1 < 0


def region_mask(G, inst, reg):
    """Voxels of a piece region. reg keys: side ('a' | 'b' | None = whole), quarter (1..4), slice ((side, j)),
    with_seed (the whole seed, testa included, is part of the piece), only_seed (the seed body; testa 'all' or 'b'
    when the side-a testa stayed in half_a's cavity), testa ('piece': the testa sheets inside the piece's selection
    stay with it), peeled (no skin)."""
    g = G["group"]
    core, testa, shell = g == "seed_core", g == "testa", G["testa_shell"]
    if reg.get("only_seed"):
        m = core | (testa & ~shell)                       # cotyledons, embryo and the sheet between the cotyledons
        if reg.get("testa", "all") == "all":
            m |= shell
        elif reg["testa"] == "b":                         # the side-a coat stayed in half_a's cavity
            m |= shell & _side_mask(G, inst, "b")
        return m
    sel = np.ones(len(g), bool)
    if reg.get("side"):
        sel &= _side_mask(G, inst, reg["side"])
    if reg.get("quarter"):
        sa, sb = V.quarter_signs(reg["quarter"] - 1)
        sel &= (sa * (G["P"] @ inst.n1) > 0) & (sb * (G["P"] @ inst.n2) > 0)
    if reg.get("slice"):
        side, j = reg["slice"]
        lo, hi = inst.meshes["pieces"][f"half_{side}_slice_{j}"]["slice_range"]
        s2 = G["P"] @ inst.n2
        sel &= _side_mask(G, inst, side) & (s2 >= lo) & (s2 < hi)
    m = sel & ~core & ~testa
    if reg.get("with_seed"):
        m |= core | testa
    elif reg.get("testa") == "piece":                     # coat sheets left in half_a's cavity (TestaIn)
        m |= shell & sel & _side_mask(G, inst, "a")
    if reg.get("peeled"):
        m &= g != "skin"
    return m


def mass_properties(G, mask):
    P, rho, dv = G["P"][mask], G["rho"][mask], G["dv"]
    w = rho * dv
    m = float(w.sum())
    if m <= 0:
        raise ValueError("empty piece region")
    c = (w[:, None] * P).sum(0) / m
    d = P - c
    I = np.eye(3) * float((w * (d ** 2).sum(1)).sum()) - (w[:, None] * d).T @ d
    h = G["h"]
    I += np.eye(3) * m * h * h / 6.0                      # each voxel's own inertia
    evals, evecs = np.linalg.eigh(I)
    groups = {gname: float(w[G["group"][mask] == gname].sum() * 1e3) for gname in GROUPS}
    return dict(mass_kg=m, com=c, inertia=I, principal=evals, axes=evecs, groups_g=groups,
                volume_cm3=float(mask.sum() * dv * 1e6))


# ===================================================================================== configuration of a state S
def _slice_meshes(side, j, testa_in, peeled):
    parts = ["skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp"] + (["seed_coat"] if side == "a" and testa_in else [])
    if peeled:
        parts.remove("skin")
    return [(f"half_{side}_slice_{j}", parts)]


def configuration(S, inst=None, n_slices=4):
    """Pieces of the fluent set S (L3 names). Returns (pieces, open bonds as (body0, body1, kind))."""
    S = set(S)
    testa_in = "TestaIn(Cavity)" in S
    seed_testa = "b" if testa_in else "all"
    pieces, bonds = [], []
    seed_reg = dict(only_seed=True, testa=seed_testa)
    if "TornFlesh(HalfB)" in S:                            # flesh torn off half_b sticks to the seed (part of the
        seed_reg["flesh_on_seed"] = True                   # configuration's identity: the seed weighs more)
    seed_piece = Piece("Seed", seed_reg, [("seed", ["seed_coat"])],
                       "seed.usdc", ["SeedOut(HalfA)"] if "SeedOut(HalfA)" in S else [])
    if "Quartered(Avocado)" in S:
        holder = next((f"Q{k}" for k in range(1, 5) if f"SeedIn(Q{k})" in S), None)
        for k in range(1, 5):
            q = f"Q{k}"
            peeled = f"Peeled({q})" in S
            mesh = [(f"quarter_{k}" + ("_peeled" if peeled else ""),
                     ["flesh_outer", "flesh_middle", "flesh_inner", "endocarp"] + ([] if peeled else ["skin"]))]
            reg = dict(quarter=k, peeled=peeled)
            pieces.append(Piece(q, reg, mesh, None, sorted(x for x in S if f"({q})" in x)))
        pieces.append(seed_piece)
        if holder is not None:                             # the last quarter lifted off with the seed: still bonded,
            bonds.append(("Seed", holder, "QuarterSeedBond:pit"))   # the spoon (PitQuarter) breaks it
        else:
            bonds += [("Seed", f"Q{k}", "QuarterSeedBond") for k in range(1, 5) if f"Lifted(Q{k})" not in S]
        return pieces, bonds
    if "Apart(HalfA,HalfB)" not in S:
        if "Scored(Avocado)" in S or "PartlyScored(Avocado)" in S:
            pieces += [Piece("HalfA", dict(side="a"), [("half_a", ["skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp"])],
                             "half_a.usdc"),
                       Piece("HalfB", dict(side="b"), [("half_b_clean", ["skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp"])],
                             "half_b.usdc"),
                       seed_piece]
            bonds += [("Seed", "HalfB", "SeedFleshBond"), ("Seed", "HalfA", "SeedFleshBond")]
            if "PartlyScored(Avocado)" in S:
                bonds.append(("HalfA", "HalfB", "BridgeBond"))
            return pieces, bonds
        return [Piece("Avocado", dict(with_seed=True), [("whole", ["skin"])], "../../whole.usdc",
                      sorted(x for x in S if "(Avocado)" in x or "Mesocarp" in x))], []
    seed_in = "SeedIn(HalfA)" in S
    torn = "TornFlesh(HalfB)" in S
    for side, P in (("a", "HalfA"), ("b", "HalfB")):
        if f"Sliced({P})" in S:
            for j in range(1, n_slices + 1):              # each slice carries its own peel (named by its half; the
                q = f"{P}_Slice{j}"                       # generic Slice1 was a false abstraction, A-generic-slice)
                peeled = f"Peeled({q})" in S
                pieces.append(Piece(q, dict(slice=(side, j), testa="piece" if testa_in else "none", peeled=peeled),
                                    _slice_meshes(side, j, testa_in, peeled), None, sorted(x for x in S if f"({q})" in x)))
            continue
        if side == "a":
            if seed_in:
                pieces.append(Piece(P, dict(side="a"), [("half_a", ["skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp"])],
                                    "half_a.usdc", ["SeedIn(HalfA)"]))
            else:
                mesh = "half_a_pitted" if testa_in else "half_a_pitted_clean"
                parts = ["skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp"] + (["seed_coat"] if testa_in else [])
                pieces.append(Piece(P, dict(side="a", testa="piece" if testa_in else "none"), [(mesh, parts)],
                                    "half_a_pitted.usdc", sorted(x for x in S if "Cavity" in x or "(HalfA)" in x)))
        else:
            pieces.append(Piece(P, dict(side="b"), [("half_b" if torn else "half_b_clean",
                                                     ["skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp"])],
                                "half_b.usdc", sorted(x for x in S if "(HalfB)" in x)))
    pieces.append(seed_piece)
    if seed_in:
        bonds.append(("Seed", "HalfA", "SeedFleshBond"))
    return pieces, bonds


# ============================================================================================ surfaces and contact
def contact_params(inst, surface):
    """Friction and linear contact stiffness / damping of one surface class at the instance's ripeness."""
    stage = inst.stage
    E = float(flesh_E_MPa(stage))
    Es = E * 1e6 / (1 - A["flesh_poisson"][1] ** 2)
    R = SGT_PARAMS["pad_radius_mm"][0] * 1e-3
    d = SGT_PARAMS["ref_indentation_mm"][0] * 1e-3
    pen = float(penetrometer_force(stage))
    p_crit, _ = EE.critical_pressure_Pa(pen)
    if surface == "skin":
        # the twin's FEM squeeze table (register squeeze_stiffness_model, DERIVED; stages 1-2 under-resolved)
        st, kt = [1, 2, 3, 4, 4.5, 5], [7.0, 5.4, 3.3, 2.4, 2.1, 1.8]
        k, src, status = float(np.interp(stage, st, kt)) * 1e3, "squeeze_stiffness_model (FEM table, k at 4 N)", "DERIVED"
        mu, mu_src = inst.params["friction_skin_rubber"], "friction_skin_rubber (instance draw)"
    elif surface == "flesh_cut":
        k, src, status = 2 * Es * math.sqrt(R * d), "Hertz, rigid pad on the flesh: k = 2 E* sqrt(R d)", "DERIVED"
        mu, mu_src = SGT_PARAMS["mu_flesh_cut"][0], "mu_flesh_cut"
    elif surface == "seed_coat":
        k, src, status = SGT_PARAMS["seed_contact_stiffness"][0], "seed_contact_stiffness", "ILLUSTRATIVE"
        mu, mu_src = SGT_PARAMS["mu_seed_coat"][0], "mu_seed_coat"
    else:
        k, src, status = SGT_PARAMS["seed_contact_stiffness"][0], "seed_contact_stiffness", "ILLUSTRATIVE"
        mu, mu_src = SGT_PARAMS["mu_seed_core"][0], "mu_seed_core"
    return dict(surface=surface, mu=float(mu), mu_source=mu_src, k_N_per_m=float(k), k_source=src, k_status=status,
                damping_ratio=SGT_PARAMS["contact_damping_ratio"][0], E_MPa=E, poisson=A["flesh_poisson"][1],
                bruise_pressure_kPa=float(p_crit) / 1e3 if surface in ("skin", "flesh_cut") else None,
                bruise_source="end_effector.critical_pressure_Pa (thumb anchor, bruise_force_ratio x penetrometer)")


def _boundary(G, mask):
    """Voxels of the region with a face neighbour outside it (the piece's surface)."""
    P = G["P"][mask]
    h = G["h"]
    ijk = np.round((P - P.min(0)) / h).astype(np.int64) + 1
    dims = ijk.max(0) + 2
    enc = lambda a: (a[:, 0] * dims[1] + a[:, 1]) * dims[2] + a[:, 2]  # noqa: E731
    have = np.sort(enc(ijk))
    out = np.zeros(len(P), bool)
    for d in np.vstack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)]):
        e = enc(ijk + d)
        pos = np.clip(np.searchsorted(have, e), 0, len(have) - 1)
        out |= have[pos] != e
    return out


def collision_compound(G, mask, mass_g, rng_seed=0, tol_mm=None, max_hulls=128):
    """Approximate convex decomposition of a piece: k-means cells of its voxels, each split in two (k-means again)
    while its hull reaches deeper than `tol_mm` (SGT_PARAMS hull_penetration_mm) into voxels that are not the
    piece's (another piece, or the cavity the seed left). Hulls are taken over the voxel centres, so the collision
    surface lies up to half a voxel inside the visual surface and hulls of pieces separated by a planar cut never
    cross the cut. Each hull is labelled with its surface class (skin if it holds skin voxels, else its dominant
    tissue)."""
    from scipy.cluster.vq import kmeans2
    from scipy.spatial import ConvexHull, cKDTree
    tol = (tol_mm or SGT_PARAMS["hull_penetration_mm"][0]) * 1e-3
    P = G["P"][mask]
    grp = G["group"][mask]
    other = G["P"][~mask]
    dv = G["dv"]
    n0 = int(np.clip(round(mass_g / 100.0 * SGT_PARAMS["hulls_per_100g"][0]), 2, 24))
    cent0, _ = kmeans2(P[::max(1, len(P) // 20000)], n0, seed=rng_seed, minit="++")
    _, lab = cKDTree(cent0).query(P)
    queue = [np.nonzero(lab == i)[0] for i in range(len(cent0))]
    cells = []

    def intrusion(hl):
        lo, hi = hl.min_bound, hl.max_bound
        sel = other[((other >= lo) & (other <= hi)).all(1)]
        if not len(sel):
            return 0.0
        d = np.hstack([sel, np.ones((len(sel), 1))]) @ hl.equations.T
        inside = (d <= 0).all(1)
        return float((-d[inside]).min(1).max()) if inside.any() else 0.0

    while queue:
        idx = queue.pop()
        if len(idx) < 8:
            continue
        try:
            hl = ConvexHull(P[idx])                        # voxel centres: the surface lies <= h/2 inside
        except Exception:  # noqa: BLE001 - a degenerate (flat) cell is dropped and counted
            continue
        if intrusion(hl) > tol and len(idx) >= 16 and len(cells) + len(queue) + 2 <= max_hulls:
            _, l2 = kmeans2(P[idx], 2, seed=rng_seed, minit="++")
            if len(set(l2.tolist())) == 2:
                queue += [idx[l2 == 0], idx[l2 == 1]]
                continue
        cells.append((idx, hl))
    hulls = []
    for idx, hull in cells:
        g_here = grp[idx]
        # dominant SURFACE: skin wins if the cell holds skin voxels (it lies on the fruit's outside)
        if (g_here == "skin").any():
            surf = "skin"
        else:
            vals, cnt = np.unique(g_here, return_counts=True)
            surf = SURFACE[vals[np.argmax(cnt)]]
        v = hull.points[hull.vertices]
        hulls.append(dict(vertices=v, faces=_reindex(hull.simplices, hull.vertices), surface=surf,
                          volume_cm3=float(hull.volume * 1e6), fit=float(hull.volume / (len(idx) * dv))))
    return hulls, None


def _reindex(simplices, verts):
    m = {int(v): i for i, v in enumerate(verts)}
    return np.array([[m[int(a)] for a in s] for s in simplices], np.int32)


def compound_quality(G, mask, hulls, probe_mask=None):
    """Hull volume over piece volume (> 1: hulls bulge out of the piece), and the share of probe voxels (e.g. the
    removed seed) that lie inside some hull (a pitted half's cavity must stay empty)."""
    from scipy.spatial import Delaunay
    V_piece = mask.sum() * G["dv"] * 1e6
    V_h = sum(h["volume_cm3"] for h in hulls)
    out = dict(hull_volume_ratio=float(V_h / V_piece), n_hulls=len(hulls))
    if probe_mask is not None and probe_mask.any():
        pts = G["P"][probe_mask][:: max(1, probe_mask.sum() // 4000)]
        inside = np.zeros(len(pts), bool)
        for h in hulls:
            inside |= Delaunay(h["vertices"]).find_simplex(pts) >= 0
        out["probe_inside_fraction"] = float(inside.mean())
    return out


# ========================================================================================== bond capacities (laws)
def bond_capacity(inst, kind, covered_deg=360.0, branch="clean"):
    """Torque and force capacity of a bond from the process laws (ILLUSTRATIVE scalings of SOURCED moduli)."""
    avo, st = inst.avo, inst.stage
    Aint, r = PRC.seed_interface(avo)
    U_si, U_f = MAT.factors(avo)
    h = MAT.layer_thickness(avo)
    form = MAT.form_of(avo)
    tw = MAT.crack(st, U_si, U_f, "twist", h_m=h, form=form)   # the fruit's crack path under torsion (avocado_materials)
    pf = MAT.crack(st, U_si, U_f, "peel_front", h_m=h, form=form)   # under a peel front (quarter lift, spoon lever)
    tau = tw["tau"]
    if kind == "SeedFleshBond:b":                          # the interface a twist breaks (half_b releases)
        T = tau * Aint * r
        law = ("avocado_process.twist_apart: tau A r, tau = min(tau_si U_si, kappa tau_f U_f) along the crack path "
               "(avocado_materials.crack)")
    elif kind == "SeedFleshBond:a":                        # half_a keeps the seed; lever capacity of the spoon
        T = tau * Aint * r * (1 + SGT_PARAMS["seed_side_asymmetry"][0])
        F = 0.3 * pf["tau"] * Aint                         # remove_seed, spoon: F = 0.3 tau A (peel front)
        return T, F, "avocado_process.remove_seed (spoon F = 0.3 tau A, peel front; knife twist T = tau A r) x side asymmetry"
    elif kind == "BridgeBond":
        T = PRC.bridge_torque_capacity(avo, inst.plane, st, covered_deg)
        law = "avocado_process.bridge_torque_capacity (flesh shear strength x polar moment of the uncut arc)"
    elif kind == "QuarterSeedBond":
        T = pf["tau"] * (Aint / 2) * r * V.P("quarter_peel_front_factor")
        law = "avocado_vignette.pull_quarter: tau (A/2) r x peel-front factor, tau along the peel-front crack path"
    elif kind == "QuarterSeedBond:pit":                    # the seed in the last quarter, levered out by the spoon
        T = pf["tau"] * (Aint / 2) * r * (1 + SGT_PARAMS["seed_side_asymmetry"][0])
        F = 0.3 * pf["tau"] * Aint / 2
        return float(T), float(F), "avocado_vignette.pit_quarter (spoon F = 0.3 tau A/2) x side asymmetry for torque"
    else:
        raise ValueError(kind)
    return float(T), float(T / max(r, 1e-6)), law


# ========================================================================================= action tokens (schema)
# mode: CONTACT = the simulator resolves it (contact forces, bond breaks); EVENT = the simulator executes the tool
# motion, the law decides the outcome. params: name -> (unit, default, (lo, hi), source). pre: the L3 axiom key.
TOKENS = {
    "SqueezeTest": dict(mode="CONTACT", step="SqueezeTest", template="CompressiveProbingTemplate",
                        corridor="CompressionCorridor", law="end_effector.bruise_force / dynamics.AvocadoTruth.squeeze",
                        params={"F_max_N": ("N", 4.0, (0.5, 8.0), "avocado_tasks SqueezeTest; FEM bench forces"),
                                "instrument": ("-", "probe", None, "end_effector.INSTRUMENTS"),
                                "site": ("-", "equator", None, "contact site on the skin")},
                        loads=[], lower="LimitReached", upper=["BruiseOnset"],
                        telos="SqueezeTelos", prohibited=[]),
    "CutRoundSeed": dict(mode="EVENT", step="CutRoundSeed", template="RoundSeedCutTemplate", corridor="CuttingCorridor",
                         law="avocado_process.cut_round_seed",
                         params={"coverage_deg": ("deg", 360.0, (355.0, 360.0), "avocado_tasks CutRoundSeed"),
                                 "F_max_N": ("N", 40.0, (15.0, 40.0), "avocado_tasks CutRoundSeed"),
                                 "azimuth_deg": ("deg", None, (0, 360), "plane through the long axis")},
                         loads=[], lower="LimitReached", upper=[], telos="ScoreTelos", prohibited=[]),
    "TwistApart": dict(mode="CONTACT", step="TwistApart", template="SeedReleaseTemplate", corridor="InterfaceLoadCorridor",
                       law="avocado_process.twist_apart", breaks=["SeedFleshBond:b", "BridgeBond"],
                       params={"T_max_Nm": ("N m", 1.5, (0.2, 1.5), "avocado_tasks TwistApart"),
                               "grip_N": ("N", None, None, "capped by the instrument's bruise force")},
                       loads=["SeedFleshBond", "BridgeBond"], lower="Slip", upper=["BulkTear", "BruiseOnset"],
                       telos="HalveTelos", prohibited=[]),
    "RemoveSeed": dict(mode="CONTACT", step="RemoveSeed", template="SpoonPitTemplate", corridor="InterfaceLoadCorridor",
                       law="avocado_process.remove_seed", breaks=["SeedFleshBond:a"],
                       params={"method": ("-", "spoon", ("spoon", "knife_twist", "squeeze_out"), "avocado_process"),
                               "F_max_N": ("N", 25.0, (5.0, 25.0), "avocado_process.remove_seed"),
                               "T_max_Nm": ("N m", 1.0, (0.2, 1.0), "avocado_process.remove_seed")},
                       loads=["SeedFleshBond"], lower="LimitReached", upper=["BulkTear"], telos="PitTelos",
                       prohibited=["KnifeStrike (method knife_twist on a hand-held half; pi_strike)"]),
    "PeelSeedCoat": dict(mode="EVENT", step="PeelSeedCoat", template="ScrapeCoatTemplate",
                         corridor="InterfaceLoadCorridor", law="avocado_process.peel_seed_coat",
                         params={"passes": ("1", 1, (1, 3), "avocado_process.peel_seed_coat")},
                         loads=["TestaFleshBond"], lower="LimitReached", upper=["BulkTear"], telos="CoatTelos",
                         prohibited=[]),
    "QuarterRoundSeed": dict(mode="EVENT", step="QuarterRoundSeed", template="RoundSeedCutTemplate",
                             corridor="CuttingCorridor", law="avocado_vignette.quarter_cut",
                             params={"F_max_N": ("N", 40.0, (15.0, 40.0), "as CutRoundSeed")},
                             loads=[], lower="LimitReached", upper=[], telos="QuarterTelos", prohibited=[]),
    "LiftQuarter": dict(mode="CONTACT", step="LiftQuarter", template="SeedReleaseTemplate",
                        corridor="InterfaceLoadCorridor", law="avocado_vignette.pull_quarter", breaks=["QuarterSeedBond"],
                        params={"k": ("1", 1, (1, 4), "quarter index (lifted in order)"),
                                "T_max_Nm": ("N m", 1.0, (0.2, 1.5), "avocado_vignette.pull_quarter"),
                                "F_max_N": ("N", 20.0, (5.0, 20.0), "avocado_vignette.pull_quarter")},
                        loads=["SeedFleshBond"], lower="Slip", upper=["BulkTear", "BruiseOnset"], telos="ReleaseTelos",
                        prohibited=["serving the last quarter, which lifts off with the seed in it (pi_seed)"]),
    "PitQuarter": dict(mode="CONTACT", step="PitQuarter", template="SpoonPitTemplate", corridor="InterfaceLoadCorridor",
                       law="avocado_vignette.pit_quarter", breaks=["QuarterSeedBond"],
                       params={"k": ("1", 4, (1, 4), "the quarter that holds the seed"),
                               "F_max_N": ("N", 25.0, (5.0, 25.0), "as RemoveSeed (spoon)")},
                       loads=["SeedFleshBond"], lower="LimitReached", upper=["BulkTear"], telos="PitTelos",
                       prohibited=[]),
    "SlicePiece": dict(mode="EVENT", step="SlicePiece", template="SliceStrokeTemplate", corridor="CuttingCorridor",
                       law="avocado_vignette.slice_piece",
                       params={"piece": ("-", "HalfB", ("HalfA", "HalfB"), "L3 piece"),
                               "n_slices": ("1", 4, (2, 8), "avocado_vignette.slice_piece"),
                               "F_max_N": ("N", 40.0, (15.0, 40.0), "as CutRoundSeed")},
                       loads=[], lower="LimitReached", upper=["Crush"], telos="SliceTelos",
                       prohibited=["slicing a piece with the seed in it"]),
    "PeelSkin": dict(mode="EVENT", step="PeelSkin", template="PeelSkinTemplate", corridor="InterfaceLoadCorridor",
                     law="avocado_vignette.peel_skin",
                     params={"piece": ("-", "Q1", None, "L3 piece (Q1..Q4 or HalfA_Slice1 .. HalfB_Slice4)"),
                             "feedback": ("bool", True, None, "switch angle / spoon on flesh seen on the skin")},
                     loads=["SkinFleshBond"], lower="LimitReached", upper=["StripBreak", "BulkTear"],
                     telos="PeelTelos", prohibited=[]),
    "Serve": dict(mode="EVENT", step="Serve", template=None, corridor=None, law="(none: a transfer)",
                  params={"pieces": ("-", ["HalfA", "HalfB"], None, "L3 pieces")}, loads=[], lower=None, upper=[],
                  telos=None, prohibited=["a served piece holds the seed (pi_seed) or seed-coat sheets (pi_coat)"]),
}
GOALS = [
    ("g_serve", "achieve", "EC12", "the requested pieces are served, edible and free of seed and seed coat"),
    ("pi_seed", "prevent", "EC15", "no served piece holds the seed"),
    ("pi_coat", "prevent", "EC15", "no served piece holds seed-coat sheets"),
    ("pi_strike", "prevent", "EC15", "no knife strike into the seed of a hand-held half"),
]


# ================================================================================================ L3 axioms (link)
@lru_cache(maxsize=1)
def l3():
    import importlib.util
    spec = importlib.util.spec_from_file_location("avocado_axioms_eval", L3_SCRIPTS / "avocado_axioms_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


INIT = frozenset({"Whole(Avocado)", "Intact(Mesocarp)", "SeedIn(Avocado)"})
GEOMETRY_IRRELEVANT = ("Bruised(", "Intact(", "Mashed(", "SkinLeft(", "FleshLost(", "Gouge(", "FleshOnSeed(", "Served")


def enabled_tokens(S):
    """(token, args) pairs whose L3 precondition holds in S (the template's affordances in this state)."""
    AX = l3().AXIOMS
    out = []
    cand = [("SqueezeTest", {}), ("CutRoundSeed", {}), ("TwistApart", {}), ("RemoveSeed", {}),
            ("PeelSeedCoat", dict(seen=True)), ("QuarterRoundSeed", {})]
    lifted = sum(1 for x in S if x.startswith("Lifted("))
    cand += [("LiftQuarter", dict(k=lifted + 1))] if lifted < 4 else []
    cand += [("PitQuarter", dict(k=k)) for k in range(1, 5)]
    cand += [("SlicePiece", dict(piece=p)) for p in ("HalfA", "HalfB")]
    cand += [("PeelSkin", dict(piece=p, switches=[])) for p in ("Q1", "Q2", "Q3", "Q4")]
    for P in ("HalfA", "HalfB"):                          # slices are peeled in order within their half (symmetry,
        nxt = next((j for j in range(1, 5) if f"Peeled({P}_Slice{j})" not in S), None)   # as quarters are lifted)
        if nxt is not None:
            cand.append(("PeelSkin", dict(piece=f"{P}_Slice{nxt}", switches=[])))
    for a, at in cand:
        if AX[a]["pre"](set(S), at):
            if a == "PeelSkin" and not l3().exists(at["piece"], set(S)):
                continue
            out.append((a, at))
    return out


def reachable_states(max_states=5000):
    """Breadth-first closure of INIT under the L3 branches (geometry-irrelevant fluents projected out)."""
    AX, inst_rel = l3().AXIOMS, l3().inst
    seen, frontier = {INIT}, [INIT]
    while frontier and len(seen) < max_states:
        nxt = []
        for S in frontier:
            for a, at in enabled_tokens(S):
                for b, (Ad, Rm) in AX[a]["branches"].items():
                    if a == "LiftQuarter":
                        last = at["k"] == 4
                        if ("seed in quarter" in b) != last:
                            continue
                    Ad2, Rm2 = {inst_rel(x, at) for x in Ad}, {inst_rel(x, at) for x in Rm}
                    T = frozenset(x for x in (set(S) | Ad2) - Rm2 if not x.startswith(GEOMETRY_IRRELEVANT))
                    if T not in seen:
                        seen.add(T)
                        nxt.append(T)
        frontier = nxt
    return seen


# ========================================================================================== the runtime (resets)
@dataclass
class TemplateState:
    S: frozenset
    covered_deg: float = 360.0
    covered2_deg: float = 360.0
    torn_chunks: list = field(default_factory=list)
    testa_remnant: float = 0.0
    events: list = field(default_factory=list)


OUTCOME_TO_BRANCH = {
    ("CutRoundSeed", "scored"): "scored", ("CutRoundSeed", "partly_scored"): "partly scored",
    ("CutRoundSeed", "no_entry"): "no entry",
    ("TwistApart", "halved"): "clean", ("TwistApart", "halved_torn"): "torn", ("TwistApart", "stuck"): "stuck",
    ("QuarterRoundSeed", "quartered"): "quartered", ("QuarterRoundSeed", "partly_quartered"): "partly quartered",
    ("QuarterRoundSeed", "no_entry"): "no entry",
    ("PeelSeedCoat", "cavity_clean"): "clean", ("PeelSeedCoat", "testa_left"): "left",
}


def apply(inst, ts: TemplateState, token, args=None, rng=None):
    """Execute one action token on the hidden truth: the law decides the outcome, the L3 branch gives the next S.
    Returns (next TemplateState, ProcessOutcome, branch)."""
    args = dict(args or {})
    rng = rng or np.random.default_rng(0)
    AX = l3().AXIOMS
    at = {"seen": True, "switches": [], **args}
    if token == "LiftQuarter":
        at.setdefault("k", sum(1 for x in ts.S if x.startswith("Lifted(")) + 1)
    if not AX[token]["pre"](set(ts.S), at):
        raise ValueError(f"{token}: L3 precondition fails: {AX[token]['pre_text']}")
    avo, st = inst.avo, inst.stage
    plane = PRC.CutPlane(inst.plane.azimuth_deg, args.get("coverage_deg", 360.0))
    new = TemplateState(ts.S, ts.covered_deg, ts.covered2_deg, list(ts.torn_chunks), ts.testa_remnant, [])
    if token == "CutRoundSeed":
        out = PRC.cut_round_seed(avo, plane, rng, st, args.get("F_max_N", 40.0))
        new.covered_deg = float(out.truth.get("coverage_deg", 0.0))
    elif token == "QuarterRoundSeed":
        out = V.quarter_cut(avo, inst.plane, rng, st, args.get("F_max_N", 40.0))
        new.covered2_deg = float(out.truth.get("coverage_deg", 0.0))
    elif token == "TwistApart":
        out = PRC.twist_apart(avo, inst.plane, rng, st, ts.covered_deg, args.get("T_max_Nm", 1.5))
        new.torn_chunks = out.truth.get("torn_chunks", [])
    elif token == "RemoveSeed":
        out = PRC.remove_seed(avo, rng, st, args.get("method", "spoon"), args.get("F_max_N", 25.0),
                              args.get("T_max_Nm", 1.0))
        new.testa_remnant = float(out.truth.get("testa_remnant_fraction", 0.0))
    elif token == "PeelSeedCoat":
        out = PRC.peel_seed_coat(avo, rng, ts.testa_remnant, args.get("passes", 1))
        new.testa_remnant = float(out.truth.get("testa_remnant_fraction", 0.0))
    elif token == "LiftQuarter":
        k = at["k"]
        out = V.pull_quarter(avo, rng, st, k - 1, args.get("T_max_Nm", 1.0), args.get("F_max_N", 20.0),
                             removed=tuple(range(k - 1)), plane=inst.plane, covered_deg=(ts.covered_deg, ts.covered2_deg))
    elif token == "PitQuarter":
        out = V.pit_quarter(avo, rng, st, args.get("F_max_N", 25.0))
    elif token == "SlicePiece":
        piece = "torn_half" if (args.get("piece") == "HalfB" and "TornFlesh(HalfB)" in ts.S) else "half"
        out = V.slice_piece(avo, rng, st, piece, args.get("n_slices", 4), args.get("F_max_N", 40.0),
                            torn_chunks=ts.torn_chunks, plane=inst.plane)
    elif token == "PeelSkin":
        kind = "quarter" if args.get("piece", "Q1").startswith("Q") else "slice"
        out = V.peel_skin(avo, rng, st, kind, args.get("feedback", True), plane=inst.plane)
    elif token == "SqueezeTest":
        F = args.get("F_max_N", 4.0)
        bF = float(EE.bruise_force(float(penetrometer_force(st)), float(flesh_E_MPa(st)), avo.p["diameter_D"],
                                   args.get("instrument", "probe")))
        out = PRC.ProcessOutcome("squeeze", True, "bruise" if F > bF else "no bruise", dict(F_N=F),
                                 dict(bruise_force_N=bF), ["BruiseOnset"] if F > bF else [])
    else:
        raise ValueError(f"{token}: no law bound")
    branch = _branch(token, out, at, ts)
    A_, R_ = AX[token]["branches"][branch]
    inst_rel = l3().inst
    S2 = (set(ts.S) | {inst_rel(x, at) for x in A_}) - {inst_rel(x, at) for x in R_}
    new.S = frozenset(S2)
    new.events = list(out.events)
    return new, out, branch


def _branch(token, out, at, ts):
    if (token, out.outcome) in OUTCOME_TO_BRANCH:
        return OUTCOME_TO_BRANCH[(token, out.outcome)]
    if token == "RemoveSeed":
        if not out.ok:
            return "stuck"
        t = "+testa" if out.truth.get("testa_remnant_fraction", 0) > 0.05 else ""
        g = "+gouge" if out.truth.get("gouges") else ""
        return f"out{t}{g}"
    if token == "PitQuarter":
        return {"pitted": "out", "pitted_gouged": "out+gouge"}.get(out.outcome, "stuck")
    if token == "LiftQuarter":
        if out.outcome == "stuck":
            return "stuck"
        if at["k"] == 4:
            return "seed in quarter"
        return "torn" if out.outcome == "torn" else "clean"
    if token == "SlicePiece":
        return {"sliced": "sliced", "sliced_partly_mashed": "sliced partly mashed", "mashed": "mashed"}.get(
            out.outcome, "stalled")
    if token == "PeelSkin":
        o = out.outcome
        return {"peeled": "peeled", "scooped": "scooped", "torn": "torn", "flesh_lost": "torn"}.get(o, "skin left")
    if token == "SqueezeTest":
        return out.outcome
    raise ValueError(f"{token}: outcome {out.outcome!r} has no L3 branch")


# ============================================================================================ build one state
_COMPOUNDS = {}


def build_state(inst, S, ts: TemplateState | None = None, with_compound=True):
    """The scene graph of state S as plain data (the USD and MJCF writers render it)."""
    G = label_grid(inst.name)
    if ts is None:
        part = SGT_PARAMS["partial_cut_deg"][0]
        ts = TemplateState(frozenset(S), covered_deg=part if "PartlyScored(Avocado)" in S else 360.0,
                           covered2_deg=part if "PartlyQuartered(Avocado)" in S else 360.0)
    pieces, open_bonds = configuration(S, inst)
    torn = "TornFlesh(HalfB)" in S
    chunk_ml = V._chunk_ml(ts.torn_chunks) if (torn and ts.torn_chunks) else (
        V.P("chunk_embedded_fraction") * 2 * 4 / 3 * math.pi * 7 * 7 * 3.5 * 1e-3 if torn else 0.0)
    out_pieces = []
    for pc in pieces:
        mask = region_mask(G, inst, pc.region)
        mp = mass_properties(G, mask)
        flesh_g = mp["groups_g"]["flesh"] + mp["groups_g"]["endocarp"]
        n_b = sum(1 for q in pieces if q.name == "HalfB" or q.name.startswith("HalfB_Slice"))
        if torn and (pc.name == "HalfB" or pc.name.startswith("HalfB_Slice")):   # the chunk left half_b (or its
            mp["mass_kg"] -= chunk_ml * 1e-6 * A["flesh_density"][1] / max(n_b, 1)  # slices, evenly)
        if torn and pc.name == "Seed":
            mp["mass_kg"] += chunk_ml * 1e-6 * A["flesh_density"][1]
        removed_g = 0.0
        if pc.region.get("peeled"):                        # the peel is discarded: not a body of the scene
            removed_g = mass_properties(G, region_mask(G, inst, {**pc.region, "peeled": False}))["mass_kg"] * 1e3 \
                - mp["mass_kg"] * 1e3
        rec = dict(name=pc.name, region=pc.region, meshes=pc.meshes, mass=mp, fluents=pc.fluents, removed_g=removed_g,
                   production=str(inst.production / pc.production) if pc.production and
                   (inst.production / pc.production).exists() else None)
        remn = {REMNANT[g]: round(v, 2) for g, v in mp["groups_g"].items() if g in REMNANT and v > 0.05}
        bonded_seed = any(b0 == "Seed" and b1 == pc.name for b0, b1, _ in open_bonds)
        servable = (pc.name not in ("Seed",)) and "seed_core" not in [g for g, v in mp["groups_g"].items() if v > 0.05] \
            and not (mp["groups_g"]["testa"] > 0.05) and not bonded_seed \
            and f"SeedIn({pc.name})" not in S                # the L3 Serve precondition (pi_seed, pi_coat)
        rec["intent"] = dict(edible_g=round(flesh_g, 2), remnants_g=remn, servable=bool(servable),
                             role="food" if servable else ("remnant" if pc.name == "Seed" else "holds remnant"))
        if with_compound:
            probe_on = pc.name == "HalfA" and "SeedOut(HalfA)" in S
            ckey = (inst.name, json.dumps(pc.region, sort_keys=True), probe_on)
            if ckey not in _COMPOUNDS:
                hulls, _ = collision_compound(G, mask, mp["mass_kg"] * 1e3)
                _COMPOUNDS[ckey] = (hulls, compound_quality(G, mask, hulls, (G["group"] == "seed_core") if probe_on else None))
            rec["collision"], rec["collision_quality"] = _COMPOUNDS[ckey]
        out_pieces.append(rec)
    bonds = []
    T_b = None                                             # the half_b interface's capacity in the hidden branch
    open_bonds = sorted(open_bonds, key=lambda b: b[1] != "HalfB")
    for b0, b1, kind in open_bonds:
        key = kind
        kind = kind.split(":")[0]                          # the ontology class (QuarterSeedBond:pit -> QuarterSeedBond)
        if kind == "SeedFleshBond":
            key = "SeedFleshBond:b" if b1 == "HalfB" else "SeedFleshBond:a"
        branch = "clean"
        if key == "SeedFleshBond:b":                       # hidden truth: does the flesh release at the seed?
            branch = "clean" if MAT.crack(inst.stage, *MAT.factors(inst.avo), "twist")["path"] == "interface" else "torn"
        T, F, law = bond_capacity(inst, key, ts.covered_deg, branch)
        if key == "SeedFleshBond:b":
            T_b = T
        if key == "SeedFleshBond:a" and T_b is not None:   # a twist must release half_b in either branch: the
            asym = 1 + SGT_PARAMS["seed_side_asymmetry"][0]  # half_a interface is stronger than the half_b one
            T = max(T, asym * T_b)                         # in the branch the hidden truth took (series load)
            law += "; at least (1 + asymmetry) x the half_b interface while both hold"
        breaks_by = {"SeedFleshBond:b": "TwistApart", "BridgeBond": "TwistApart", "SeedFleshBond:a": "RemoveSeed",
                     "QuarterSeedBond": "LiftQuarter", "QuarterSeedBond:pit": "PitQuarter"}[key]
        bonds.append(Bond(f"{b0}_{b1}", b0, b1, kind, T, F, breaks_by, law,
                          branch if breaks_by == "TwistApart" else "out"))
    contact = {s: contact_params(inst, s) for s in ("skin", "flesh_cut", "seed_coat", "seed_core")}
    return dict(instance=inst.name, stage=inst.stage, fluents=sorted(S), pieces=out_pieces, bonds=bonds,
                contact=contact, tokens=[dict(token=a, args=at, **{k: v for k, v in TOKENS[a].items()})
                                         for a, at in enabled_tokens(S)],
                goals=GOALS, state_key=state_key(S))


def state_key(S):
    """A short, stable file name for a fluent set."""
    import hashlib
    core = sorted(x for x in S)
    words = []
    for x in core:
        n = x.replace("(", "_").replace(")", "").replace(",", "_").replace("Avocado", "").strip("_")
        if n.startswith(("Intact", "SeedIn_Avocado")):
            continue
        words.append(n.rstrip("_"))
    tag = "-".join(words)[:60] or "whole"
    return tag + "-" + hashlib.sha1("|".join(core).encode()).hexdigest()[:6]
