"""Writers of the avocado scene-graph template (food/avocado_sgt.py): one state as a USD stage with UsdPhysics (PhysX
reads it: Isaac Sim) and as an MJCF model (MuJoCo: CRAM's simulator).

USD layout of a state (the WORLD, i.e. the simulator's ground truth: bond capacities and the hidden release branch
are truth; the robot's SDT node keeps its own beliefs in sdt.usda / sdt_belief.usda, never this file):

  /Avocado                         sgt:* (template, instance, stage, fluents, state key), int:* (goals)
    /Looks/<part>                  preview materials (UsdPreviewSurface; colours from the twin's ripeness models)
    /PhysicsMaterials/<piece>_<s>  friction + compliant contact (PhysxMaterialAPI attributes) + bruise pressure
    /Pieces/<piece>                rigid body (MassAPI from the label field), int:* (edible mass, remnants, role)
      /Visual/<part>               references parts.usdc (shared mesh library of the instance)
      /Production                  (variant fidelity=production) reference to the production state usdc
      /Collision/hull_<i>          convex hull, guide purpose, bound to the surface's physics material
    /Bonds/<bond>                  breakable fixed joint (physics:breakForce / breakTorque), sgt:bondType ...
    /Tokens/<token>                the action token's schema: mode, parameters, L3 precondition and branches,
                                   law, loaded bonds, corridor edges, telos, prohibited outcomes
The MJCF model holds the same bodies (free joints), visual and collision geoms, welds for the bonds, and the
capacities as <custom> numerics; MujocoBondMonitor breaks a weld when its constraint wrench exceeds its capacity.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PART_LOOK = {"skin": "Skin", "flesh_outer": "FleshOuter", "flesh_middle": "FleshMiddle", "flesh_inner": "FleshInner",
             "endocarp": "Endocarp", "seed_coat": "SeedCoat"}
ROUGH = {"skin": 0.45, "flesh_outer": 0.30, "flesh_middle": 0.30, "flesh_inner": 0.30, "endocarp": 0.35,
         "seed_coat": 0.70}                               # ILLUSTRATIVE: glossy cuticle, wet oily flesh, papery testa


def part_colours(inst):
    from food.avocado import flesh_band_colours, skin_colour
    o, m, i = flesh_band_colours(inst.stage)
    return {"skin": tuple(map(float, skin_colour(inst.stage))), "flesh_outer": tuple(map(float, o)),
            "flesh_middle": tuple(map(float, m)), "flesh_inner": tuple(map(float, i)),
            "endocarp": (0.88, 0.84, 0.55), "seed_coat": (0.42, 0.22, 0.12)}


# ================================================================================================= USD
def cut_face_up(region, inst):
    """The direction the piece's cut faces look (asset frame), from the cut planes that made it: half_a's cut face
    looks along -n1, half_b's along +n1 (half_a lies on +n1); a quarter's two faces give their bisector; a slice shows
    its half's face. None for the whole fruit and the seed (no cut face)."""
    n1, n2 = inst.n1, inst.n2
    if region.get("quarter"):
        from food import avocado_vignette as V
        sa, sb = V.quarter_signs(region["quarter"] - 1)
        v = -sa * n1 - sb * n2
    elif region.get("slice"):
        v = -n1 if region["slice"][0] == "a" else n1
    elif region.get("side") == "a":
        v = -n1
    elif region.get("side") == "b":
        v = n1
    else:
        return None
    return v / np.linalg.norm(v)


def write_parts_library(inst, path):
    """All piece meshes of the instance's manifest as one binary layer: /Lib/<piece>/<part>."""
    import trimesh
    from pxr import Usd, UsdGeom, Vt
    path = Path(path)
    if path.exists():
        return path
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    lib = UsdGeom.Scope.Define(st, "/Lib")
    st.SetDefaultPrim(lib.GetPrim())
    for piece, rec in inst.meshes["pieces"].items():
        if rec.get("own_frame"):
            continue
        UsdGeom.Scope.Define(st, f"/Lib/{piece}")
        for part in rec["parts"]:
            m = trimesh.load(inst.mesh_dir / part["file"], force="mesh")
            g = UsdGeom.Mesh.Define(st, f"/Lib/{piece}/{part['part']}")
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertices, np.float32)))
            g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(m.faces, np.int32).ravel()))
            g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            g.CreateExtentAttr([tuple(map(float, m.bounds[0])), tuple(map(float, m.bounds[1]))])
    st.GetRootLayer().Save()
    return path


def write_usd(state, inst, path, parts_lib):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    from food import avocado_sgt as T
    path = Path(path)
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Avocado")
    st.SetDefaultPrim(root.GetPrim())
    Usd.ModelAPI(root.GetPrim()).SetKind("component")
    R = root.GetPrim()

    def attr(prim, name, typ, val):
        prim.CreateAttribute(name, typ, custom=True).Set(val)

    S = Sdf.ValueTypeNames
    attr(R, "sgt:template", S.String, "AvocadoSceneGraphTemplate/1 (HouseholdTwin food/avocado_sgt.py)")
    attr(R, "sgt:layer", S.String, "world (simulator ground truth); the robot's beliefs live in the SDT node")
    attr(R, "sgt:instance", S.String, inst.name)
    attr(R, "sgt:ripenessStage", S.Double, float(inst.stage))
    attr(R, "sgt:fluents", S.StringArray, Vt.StringArray(state["fluents"]))
    attr(R, "sgt:stateKey", S.String, state["state_key"])
    attr(R, "sgt:ontology", S.StringArray, Vt.StringArray([T.ONT + m for m in
                                                           ("preparation", "force-dynamics", "twin-episodes", "competence")]))
    attr(R, "int:goals", S.String, json.dumps([dict(id=g, former=f, axiom=a, text=t) for g, f, a, t in state["goals"]]))
    UsdGeom.Scope.Define(st, "/Avocado/Looks")
    looks = {}
    for part, rgb in part_colours(inst).items():
        mat = UsdShade.Material.Define(st, f"/Avocado/Looks/{PART_LOOK[part]}")
        sh = UsdShade.Shader.Define(st, f"/Avocado/Looks/{PART_LOOK[part]}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]   # UsdPreviewSurface: linear
        sh.CreateInput("diffuseColor", S.Color3f).Set(Gf.Vec3f(*lin))
        sh.CreateInput("roughness", S.Float).Set(ROUGH[part])
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        looks[part] = mat
    UsdGeom.Scope.Define(st, "/Avocado/PhysicsMaterials")
    UsdGeom.Scope.Define(st, "/Avocado/Pieces")
    vs = R.GetVariantSets().AddVariantSet("fidelity")
    for v in ("preview", "production"):
        vs.AddVariant(v)
    vs.SetVariantSelection("preview")
    lib = Path(parts_lib).resolve()
    rel_lib = "./" + lib.name if lib.parent == path.resolve().parent else str(lib)
    poses = rest_layout(state)
    for pc in state["pieces"]:
        P = f"/Avocado/Pieces/{pc['name']}"
        x = UsdGeom.Xform.Define(st, P)
        x.AddTransformOp().Set(Gf.Matrix4d(*poses[pc["name"]].T.ravel().tolist()))   # USD: row vectors
        prim = x.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mp = pc["mass"]
        ma = UsdPhysics.MassAPI.Apply(prim)
        ma.CreateMassAttr(float(mp["mass_kg"]))
        ma.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, mp["com"])))
        ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, mp["principal"])))
        ax = mp["axes"] if np.linalg.det(mp["axes"]) > 0 else mp["axes"] * np.array([1, 1, -1])
        q = Gf.Matrix3d(*ax.T.ravel().tolist()).ExtractRotation().GetQuat()     # rows = principal axes (row vectors)
        ma.CreatePrincipalAxesAttr(Gf.Quatf(q))
        attr(prim, "sgt:fluents", S.StringArray, Vt.StringArray(pc["fluents"]))
        attr(prim, "sgt:massSource", S.String, "label field (food/avocado.py tissue_of) x tissue densities")
        attr(prim, "sgt:tissueMass_g", S.String, json.dumps({k: round(v, 3) for k, v in mp["groups_g"].items()}))
        attr(prim, "int:role", S.String, pc["intent"]["role"])
        attr(prim, "int:edibleMass_g", S.Double, float(pc["intent"]["edible_g"]))
        attr(prim, "int:remnants_g", S.String, json.dumps(pc["intent"]["remnants_g"]))
        attr(prim, "int:servable", S.Bool, bool(pc["intent"]["servable"]))
        up = cut_face_up(pc.get("region", {}), inst)
        if up is not None:                                 # where the piece's cut faces look (asset frame)
            attr(prim, "sgt:presentUp", S.Float3, Gf.Vec3f(*map(float, up)))
        vis = UsdGeom.Scope.Define(st, P + "/Visual")
        for mesh_piece, parts in pc["meshes"]:
            for part in parts:
                g = UsdGeom.Mesh.Define(st, f"{P}/Visual/{mesh_piece}_{part}")
                g.GetPrim().GetReferences().AddReference(rel_lib, f"/Lib/{mesh_piece}/{part}")
                UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(looks[part])
        if pc.get("production"):
            vs.SetVariantSelection("production")
            with vs.GetVariantEditContext():
                pr = UsdGeom.Xform.Define(st, P + "/Production")
                pr.GetPrim().GetReferences().AddReference(str(Path(pc["production"]).resolve()))
                UsdGeom.Imageable(vis.GetPrim()).MakeInvisible()
            vs.SetVariantSelection("preview")
        UsdGeom.Scope.Define(st, P + "/Collision")
        mats = {}
        for i, h in enumerate(pc.get("collision", [])):
            s = h["surface"]
            if s not in mats:
                c = state["contact"][s]
                mpath = f"/Avocado/PhysicsMaterials/{pc['name']}_{s}"
                pm = UsdShade.Material.Define(st, mpath)
                pa = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
                pa.CreateStaticFrictionAttr(c["mu"])
                pa.CreateDynamicFrictionAttr(c["mu"])
                pa.CreateRestitutionAttr(0.0)
                pm.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
                m_eff = float(mp["mass_kg"])
                attr(pm.GetPrim(), "physxMaterial:compliantContactStiffness", S.Float, c["k_N_per_m"])
                attr(pm.GetPrim(), "physxMaterial:compliantContactDamping", S.Float,
                     2 * c["damping_ratio"] * math.sqrt(c["k_N_per_m"] * m_eff))
                attr(pm.GetPrim(), "sgt:kSource", S.String, f"{c['k_source']} [{c['k_status']}]")
                attr(pm.GetPrim(), "sgt:muSource", S.String, c["mu_source"])
                if c["bruise_pressure_kPa"]:
                    attr(pm.GetPrim(), "sgt:bruisePressure_kPa", S.Double, c["bruise_pressure_kPa"])
                attr(pm.GetPrim(), "sgt:fleshE_MPa", S.Double, c["E_MPa"])
                mats[s] = pm
            g = UsdGeom.Mesh.Define(st, f"{P}/Collision/hull_{i}")
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(h["vertices"], np.float32)))
            g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(h["faces"])))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(h["faces"], np.int32).ravel()))
            g.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[s], UsdShade.Tokens.weakerThanDescendants, "physics")
            attr(g.GetPrim(), "sgt:surface", S.String, s)
    UsdGeom.Scope.Define(st, "/Avocado/Bonds")
    for b in state["bonds"]:
        j = UsdPhysics.FixedJoint.Define(st, f"/Avocado/Bonds/{b.name}")
        j.CreateBody0Rel().SetTargets([f"/Avocado/Pieces/{b.body0}"])
        j.CreateBody1Rel().SetTargets([f"/Avocado/Pieces/{b.body1}"])
        c = Gf.Vec3f(*map(float, inst.avo.seed_c))
        j.CreateLocalPos0Attr(c)
        j.CreateLocalPos1Attr(c)
        j.CreateBreakForceAttr(float(b.force_cap_N))
        j.CreateBreakTorqueAttr(float(b.torque_cap_Nm))
        jp = j.GetPrim()
        attr(jp, "sgt:bondType", S.String, b.kind)
        attr(jp, "sgt:ontologyClass", S.String, T.ONT + "force-dynamics#" + b.kind)
        attr(jp, "sgt:breaksBy", S.String, b.breaks_by)
        attr(jp, "sgt:law", S.String, b.law)
        attr(jp, "sgt:branchOnBreak", S.String, b.branch_on_break)
    UsdGeom.Scope.Define(st, "/Avocado/Tokens")
    for tk in state["tokens"]:
        p = UsdGeom.Scope.Define(st, f"/Avocado/Tokens/{tk['token']}").GetPrim()
        attr(p, "sgt:mode", S.String, tk["mode"])
        attr(p, "sgt:step", S.String, T.ONT + "preparation#" + tk["step"])
        attr(p, "sgt:forceTemplate", S.String, tk["template"] or "")
        attr(p, "sgt:corridor", S.String, tk["corridor"] or "")
        attr(p, "sgt:law", S.String, tk["law"])
        attr(p, "sgt:args", S.String, json.dumps(tk["args"], default=str))
        attr(p, "sgt:params", S.String, json.dumps(tk["params"], default=str))
        attr(p, "sgt:pre", S.String, T.l3().AXIOMS[tk["token"]]["pre_text"])
        attr(p, "sgt:branches", S.StringArray, Vt.StringArray(list(T.l3().AXIOMS[tk["token"]]["branches"])))
        attr(p, "sgt:loads", S.StringArray, Vt.StringArray(tk["loads"]))
        attr(p, "sgt:lowerEdge", S.String, tk["lower"] or "")
        attr(p, "sgt:upperEdge", S.StringArray, Vt.StringArray(tk["upper"]))
        attr(p, "int:telos", S.String, (T.ONT + "preparation#" + tk["telos"]) if tk["telos"] else "")
        attr(p, "int:prohibited", S.StringArray, Vt.StringArray(tk["prohibited"]))
    st.GetRootLayer().Save()
    return path


# ================================================================================================ MJCF
def rest_layout(state, gap=0.015, lift=0.001):
    """At-rest poses of the pieces (4x4 world transforms of their asset frames): pieces held together by bonds form
    one group; each group lies in the most probable stable pose of the convex hull of its collision compound
    (trimesh compute_stable_poses), and the groups lie side by side along x with `gap` between them, on z = 0.
    One group (an intact or scored fruit) lies on its side. The pose inside a group is the asset frame's."""
    import trimesh
    names = [p["name"] for p in state["pieces"]]
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            n = parent[n]
        return n
    for b in state["bonds"]:
        parent[root(b.body0)] = root(b.body1)
    groups = {}
    for n in names:
        groups.setdefault(root(n), []).append(n)
    verts = {p["name"]: np.vstack([h["vertices"] for h in p.get("collision", [])]) for p in state["pieces"]}
    poses, x = {}, 0.0
    for g in sorted(groups.values(), key=lambda g: -sum(len(verts[n]) for n in g)):
        hull = trimesh.Trimesh(np.vstack([verts[n] for n in g])).convex_hull
        Ts, prob = trimesh.poses.compute_stable_poses(hull, n_samples=1)
        T = np.asarray(Ts[int(np.argmax(prob))]) if len(Ts) else np.eye(4)
        V = trimesh.transform_points(hull.vertices, T)
        lo, hi = V.min(0), V.max(0)
        T = trimesh.transformations.translation_matrix([x - lo[0], -(lo[1] + hi[1]) / 2, lift - lo[2]]) @ T
        x += (hi[0] - lo[0]) + gap
        for n in g:
            poses[n] = T
    shift = trimesh.transformations.translation_matrix([-(x - gap) / 2, 0, 0])
    return {n: shift @ T for n, T in poses.items()}


def _quat(T):
    import trimesh
    return trimesh.transformations.quaternion_from_matrix(T)      # w, x, y, z


ROLL = dict(torsion_m=0.005, rolling_m=0.002)
"""Torsional and rolling friction (MuJoCo condim 6, lengths in m), ILLUSTRATIVE: a soft fruit on a board stops rolling
through the hysteresis of its contact (contact half-width of a few mm); without it a whole fruit rolls forever."""
TIMESTEP = 0.001
TC_MIN = 5 * TIMESTEP


def write_mjcf(state, inst, path, z0=0.05):
    from xml.sax.saxutils import quoteattr
    cols = part_colours(inst)
    L = ['<mujoco model=%s>' % quoteattr(f"{inst.name}_{state['state_key']}"),
         f'  <compiler angle="radian" meshdir="{inst.mesh_dir.resolve()}" autolimits="true"/>',
         f'  <option timestep="{TIMESTEP}" cone="elliptic" impratio="10"/>', '  <asset>']
    used = set()
    for pc in state["pieces"]:
        for mesh_piece, parts in pc["meshes"]:
            for part in parts:
                key = f"v_{mesh_piece}_{part}"
                if key not in used:
                    f = next(p["file"] for p in inst.meshes["pieces"][mesh_piece]["parts"] if p["part"] == part)
                    L.append(f'    <mesh name="{key}" file="{f}"/>')
                    used.add(key)
        for i, h in enumerate(pc.get("collision", [])):
            v = " ".join(f"{x:.5f}" for x in np.asarray(h["vertices"]).ravel())
            L.append(f'    <mesh name="h_{pc["name"]}_{i}" vertex="{v}"/>')
    for part, rgb in cols.items():
        L.append(f'    <material name="m_{part}" rgba="{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} 1" '
                 f'specular="{0.5 if part == "skin" else 0.3}" shininess="{1 - ROUGH[part]:.2f}"/>')
    L += ['  </asset>', '  <worldbody>']
    poses = rest_layout(state)
    for pc in state["pieces"]:
        mp = pc["mass"]
        I = mp["inertia"]
        T = poses[pc["name"]]
        q = _quat(T)
        L.append(f'    <body name="{pc["name"]}" pos="{T[0, 3]:.6f} {T[1, 3]:.6f} {T[2, 3]:.6f}" '
                 f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">')
        L.append('      <freejoint/>')
        L.append(f'      <inertial pos="{mp["com"][0]:.6f} {mp["com"][1]:.6f} {mp["com"][2]:.6f}" mass="{mp["mass_kg"]:.6f}" '
                 f'fullinertia="{I[0,0]:.4e} {I[1,1]:.4e} {I[2,2]:.4e} {I[0,1]:.4e} {I[0,2]:.4e} {I[1,2]:.4e}"/>')
        for mesh_piece, parts in pc["meshes"]:
            for part in parts:
                L.append(f'      <geom type="mesh" mesh="v_{mesh_piece}_{part}" material="m_{part}" contype="0" '
                         f'conaffinity="0" group="1" mass="0"/>')
        for i, h in enumerate(pc.get("collision", [])):
            c = state["contact"][h["surface"]]
            # time-constant form: the contact behaves as a spring k on the piece's mass (omega = sqrt(k / m)),
            # clamped at TC_MIN (5 time steps; stiffer contacts, the seed's, are not resolvable at this step and
            # come out softer than stated), damped as the template says
            tc = max(math.sqrt(mp["mass_kg"] / c["k_N_per_m"]), TC_MIN)
            L.append(f'      <geom name="{pc["name"]}_hull_{i}" type="mesh" mesh="h_{pc["name"]}_{i}" group="3" mass="0" '
                     f'condim="6" friction="{c["mu"]:.3f} {ROLL["torsion_m"]} {ROLL["rolling_m"]}" '
                     f'solref="{tc:.5f} {c["damping_ratio"]:.2f}" '
                     f'solimp="0.95 0.99 0.001" rgba="0.8 0.2 0.2 0.3"/>')
        L.append('    </body>')
    L.append('  </worldbody>')
    if state["bonds"]:
        L.append('  <equality>')
        for b in state["bonds"]:
            L.append(f'    <weld name="{b.name}" body1="{b.body0}" body2="{b.body1}" solref="{TC_MIN:.4f} 1"/>')
        L.append('  </equality>')
        L.append('  <contact>')                            # bonded pieces do not collide with each other (as
        for b in state["bonds"]:                           # PhysX joints by default); static in MuJoCo, so they
            L.append(f'    <exclude body1="{b.body0}" body2="{b.body1}"/>')   # stay excluded after a break
        L.append('  </contact>')
    L.append('  <custom>')
    L.append(f'    <text name="sgt:fluents" data="{";".join(state["fluents"])}"/>')
    sc = inst.avo.seed_c
    L.append(f'    <numeric name="sgt:bond_anchor" data="{sc[0]:.6f} {sc[1]:.6f} {sc[2]:.6f}"/>')
    for b in state["bonds"]:
        L.append(f'    <numeric name="bond:{b.name}:torque_cap_Nm" data="{b.torque_cap_Nm:.6g}"/>')
        L.append(f'    <numeric name="bond:{b.name}:force_cap_N" data="{b.force_cap_N:.6g}"/>')
        L.append(f'    <text name="bond:{b.name}:breaks_by" data="{b.breaks_by} -> {b.branch_on_break}"/>')
    for j, tk in enumerate(state["tokens"]):
        tag = "_".join(str(v) for v in tk["args"].values() if isinstance(v, (str, int)) and not isinstance(v, bool))
        L.append(f'    <text name="token:{j}:{tk["token"]}{(":" + tag) if tag else ""}" data="{tk["mode"]}: {tk["law"]}"/>')
    L += ['  </custom>', '</mujoco>']
    Path(path).write_text("\n".join(L) + "\n")
    return Path(path)


class MujocoBondMonitor:
    """Breaks a bond (deactivates its weld) when the wrench it transmits exceeds the bond's capacity for `hold`
    consecutive steps, and reports the break as the force-dynamic event of the L3 branch. The wrench is the bond
    constraint's generalized force on the second body (J^T f over the weld's rows: force in the world frame,
    torque taken about the bond anchor, the seed centre, sgt:bond_anchor). Call step(model, data) after mj_step."""

    def __init__(self, model, state, hold=3):
        import mujoco
        self.mj = mujoco
        self.caps, self.count, self.hold = {}, {}, hold
        for b in state["bonds"]:
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, b.name)
            b1 = int(model.eq_obj2id[i])
            jnt = int(model.body_jntadr[b1])
            self.caps[i] = (b, b.force_cap_N, b.torque_cap_Nm, b1, int(model.jnt_dofadr[jnt]))
            self.count[i] = 0
        a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "sgt:bond_anchor")
        self.anchor = np.array(model.numeric_data[model.numeric_adr[a]:model.numeric_adr[a] + 3]) if a >= 0 else np.zeros(3)
        self.broken = []

    def wrench(self, model, data, i, body, dof):
        mj = self.mj
        vec = np.zeros(data.nefc)
        rows = (data.efc_type[:data.nefc] == mj.mjtConstraint.mjCNSTR_EQUALITY) & (data.efc_id[:data.nefc] == i)
        vec[rows] = data.efc_force[:data.nefc][rows]
        qf = np.zeros(model.nv)
        mj.mj_mulJacTVec(model, data, qf, vec)
        F = qf[dof:dof + 3]
        R = data.xmat[body].reshape(3, 3)
        T_o = R @ qf[dof + 3:dof + 6]                      # free joint: torque about the body origin, local frame
        A = data.xpos[body] + R @ self.anchor
        T = T_o + np.cross(data.xpos[body] - A, F)         # about the anchor
        return float(np.linalg.norm(F)), float(np.linalg.norm(T))

    def step(self, model, data, t=None):
        for i, (b, Fcap, Tcap, body, dof) in self.caps.items():
            if not data.eq_active[i]:
                continue
            F, Tq = self.wrench(model, data, i, body, dof)
            self.count[i] = self.count[i] + 1 if (F > Fcap or Tq > Tcap) else 0
            if self.count[i] >= self.hold:
                data.eq_active[i] = 0
                self.broken.append(dict(bond=b.name, t=t, F_N=F, T_Nm=Tq, branch=b.branch_on_break,
                                        by="force" if F > Fcap else "torque",
                                        event="InterfaceFracture" if b.branch_on_break == "clean" else "BulkTear"))
        return self.broken
