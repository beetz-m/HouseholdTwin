"""Build the avocado scene-graph template package of one instance: every piece configuration the L3 action axioms can
reach, as a USD stage (UsdPhysics, PhysX) and an MJCF model (MuJoCo), plus the discrete transition graph
(state --token/branch--> state) and the checks. Edit food/avocado_sgt.py / food/sgt_writers.py, not the outputs.

Outputs (gitignored, rebuild with this script):
  assets/food/<instance>/sgt/parts.usdc              shared mesh library (the instance's piece meshes)
  assets/food/<instance>/sgt/<state_key>.usda / .xml one per distinct piece configuration
  assets/food/<instance>/sgt/index.json              states -> configuration file, enabled tokens, transitions
Result (committed): test_reports/avocado_sgt.json

    ~/Documents/LabAutomationTwin/env_cad/bin/python scripts/build_avocado_sgt.py [avocado_4]
    then (MJCF compile check): ~/.virtualenvs/cram-env/bin/python scripts/build_avocado_sgt.py --mjcf-check [avocado_4]
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def signature(pieces, bonds):
    return json.dumps([sorted((p.name, json.dumps(p.region, sort_keys=True), json.dumps(p.meshes)) for p in pieces),
                       sorted(bonds)], sort_keys=True)


def build(name):
    from food import avocado_sgt as T
    from food import sgt_writers as W
    t0 = time.time()
    inst = T.load_instance(name)
    out = ROOT / "assets/food" / name / "sgt"
    out.mkdir(parents=True, exist_ok=True)
    lib = W.write_parts_library(inst, out / "parts.usdc")
    states = sorted(T.reachable_states(), key=lambda s: (len(s), sorted(s)))
    by_sig, index = {}, {}
    for S in states:
        pcs, bonds = T.configuration(S, inst)
        by_sig.setdefault(signature(pcs, bonds), []).append(S)
    whole = T.build_state(inst, T.INIT, with_compound=False)
    m_whole = whole["pieces"][0]["mass"]["mass_kg"]
    rows, problems, built = [], [], {}
    for sig, group in by_sig.items():
        S = group[0]
        st = T.build_state(inst, S)
        key = st["state_key"]
        built[key] = st
        W.write_usd(st, inst, out / f"{key}.usda", lib)
        W.write_mjcf(st, inst, out / f"{key}.xml")
        m_sum = sum(p["mass"]["mass_kg"] for p in st["pieces"])
        removed = sum(p["removed_g"] for p in st["pieces"]) * 1e-3
        row = dict(key=key, fluents=st["fluents"], n_states=len(group), pieces=[], bonds=[],
                   mass_sum_g=m_sum * 1e3, discarded_peel_g=removed * 1e3,
                   mass_conservation=(m_sum + removed) / m_whole - 1,
                   overlap=_overlaps(T, inst, st), tokens=[t["token"] for t in st["tokens"]])
        for pair, depth_mm in row["overlap"].items():
            if depth_mm > PEN_MAX_MM:
                problems.append(f"{key}: {pair.split('|')[0]} reaches {depth_mm:.2f} mm into {pair.split('|')[1]}'s "
                                f"collision compound at rest (> {PEN_MAX_MM} mm interpenetration at t = 0)")
        G = T.label_grid(name)
        owner = np.zeros(len(G["P"]), int)
        for p in st["pieces"]:
            owner += T.region_mask(G, inst, p["region"]).astype(int)
        removed_vox = sum(int(T.region_mask(G, inst, {**p["region"], "peeled": False}).sum()
                              - T.region_mask(G, inst, p["region"]).sum()) for p in st["pieces"])
        row["voxels_shared"] = int((owner > 1).sum())
        row["voxels_unowned"] = int((owner == 0).sum()) - removed_vox
        if row["voxels_shared"] or row["voxels_unowned"]:
            problems.append(f"{key}: piece regions are not a partition of the fruit ({row['voxels_shared']} voxels in "
                            f"two pieces, {row['voxels_unowned']} in none beyond the discarded peel)")
        for p in st["pieces"]:
            I = p["mass"]["principal"]
            pd = bool((I > 0).all() and I[0] + I[1] >= I[2] * 0.999 and I[1] + I[2] >= I[0] and I[0] + I[2] >= I[1])
            q = p.get("collision_quality", {})
            row["pieces"].append(dict(name=p["name"], mass_g=p["mass"]["mass_kg"] * 1e3, inertia_ok=pd,
                                      com_mm=(np.asarray(p["mass"]["com"]) * 1e3).round(2).tolist(),
                                      principal_kgm2=[float(x) for x in I], intent=p["intent"], **q,
                                      production=bool(p.get("production")),
                                      surfaces=sorted({h["surface"] for h in p.get("collision", [])})))
            if not pd:
                problems.append(f"{key}/{p['name']}: inertia not positive definite / triangle inequality")
            if q.get("hull_volume_ratio", 1) > 1.05:
                problems.append(f"{key}/{p['name']}: hulls exceed the piece by {q['hull_volume_ratio'] - 1:.0%}")
            if q.get("probe_inside_fraction", 0) > 0.05:
                problems.append(f"{key}/{p['name']}: {q['probe_inside_fraction']:.0%} of the removed seed's volume "
                                "lies inside the collision compound (cavity filled)")
        for b in st["bonds"]:
            row["bonds"].append(dict(name=b.name, kind=b.kind, torque_cap_Nm=b.torque_cap_Nm, force_cap_N=b.force_cap_N,
                                     breaks_by=b.breaks_by, branch=b.branch_on_break))
        if abs(row["mass_conservation"]) > 0.005:
            problems.append(f"{key}: piece masses sum to {row['mass_conservation']:+.2%} of the whole fruit")
        rows.append(row)
        for s in group:
            index[T.state_key(s)] = dict(fluents=sorted(s), configuration=key,
                                         tokens=[dict(token=a, args=at) for a, at in T.enabled_tokens(s)])
    # transitions: state -token/branch-> state (the discrete causal structure)
    AX, inst_rel = T.l3().AXIOMS, T.l3().inst
    keyset = {T.state_key(s): s for s in states}
    n_edges = 0
    for k, rec in index.items():
        S = keyset[k]
        rec["next"] = []
        for a, at in T.enabled_tokens(S):
            for b, (Ad, Rm) in AX[a]["branches"].items():
                if a == "LiftQuarter" and (("seed in quarter" in b) != (at["k"] == 4)):
                    continue
                Tn = frozenset(x for x in (set(S) | {inst_rel(x, at) for x in Ad}) - {inst_rel(x, at) for x in Rm}
                               if not x.startswith(T.GEOMETRY_IRRELEVANT))
                rec["next"].append(dict(token=a, args=at, branch=b, to=T.state_key(Tn)))
                n_edges += 1
    (out / "index.json").write_text(json.dumps(dict(instance=name, states=index), indent=1, default=str))
    ch = structural_changes(T, inst, index, built)            # index = {instance, states}
    (out / "changes.json").write_text(json.dumps(ch, indent=1, default=float))
    contact = {s: {k: v for k, v in c.items()} for s, c in whole["contact"].items()}
    res = dict(instance=name, git=_git(), stage=inst.stage, built_s=round(time.time() - t0, 1),
               whole_mass_g=m_whole * 1e3, whole_mass_record_g=inst.mass_record_g,
               whole_tissue_g=whole["pieces"][0]["mass"]["groups_g"],
               mass_ratio_seed_skin_flesh_pct=_ratios(whole["pieces"][0]["mass"]["groups_g"]),
               register_mass_ratio="16:12:72 (avocadosource) / 14:13:73 (uspto) [SOURCED]",
               n_states=len(states), n_configurations=len(rows), n_transitions=n_edges,
               contact=contact, params={k: list(v) for k, v in T.SGT_PARAMS.items()},
               configurations=rows, problems=problems,
               inputs=_hashes([ROOT / "food/avocado_sgt.py", ROOT / "food/sgt_writers.py",
                               T.L3_SCRIPTS / "avocado_axioms_eval.py", inst.mesh_dir / "manifest.json"]))
    rep = ROOT / "test_reports/avocado_sgt.json"
    rep.write_text(json.dumps(res, indent=1, default=float))
    print(f"avocado SGT {name}: {len(states)} states, {len(rows)} configurations, {n_edges} transitions, "
          f"whole {m_whole * 1e3:.1f} g (record {inst.mass_record_g:.1f} g), {len(problems)} problems, "
          f"{time.time() - t0:.0f} s -> {out}")
    for p in problems:
        print("  PROBLEM", p)
    return 1 if problems else 0


PEN_MAX_MM = 1.0       # METHOD: below the soft contact's own sag under the fruit's weight (k ~ 3 N/mm, 2 N)


def structural_changes(T, inst, index, built):
    """The configurations and the structural changes between them (for the explorer): which action, with which
    branch, turns which configuration into which; per change the lineage of the pieces (a new piece derives from an
    old one when they share anatomical volume: shared mass over the label field), the pieces kept (same region), the
    pieces created and removed, the bonds broken and the material discarded (the peel)."""
    G = T.label_grid(inst.name)
    w = G["rho"] * G["dv"] * 1e3                           # g per voxel
    masks = {}

    def mask(ck, pc):
        k = (ck, pc["name"])
        if k not in masks:
            masks[k] = T.region_mask(G, inst, pc["region"])
        return masks[k]
    centre = (G["P"] * G["rho"][:, None]).sum(0) / G["rho"].sum()
    configs = {}
    for ck, st in built.items():
        configs[ck] = dict(fluents=st["fluents"], pieces=[dict(
            name=p["name"], meshes=[[mp, parts] for mp, parts in p["meshes"]], mass_g=p["mass"]["mass_kg"] * 1e3,
            tissue_g=p["mass"]["groups_g"], intent=p["intent"], region=p["region"],
            com_mm=(np.asarray(p["mass"]["com"]) * 1e3).round(3).tolist(),
            dir=(np.asarray(p["mass"]["com"]) - centre).round(5).tolist()) for p in st["pieces"]],
            bonds=[dict(name=b.name, a=b.body0, b=b.body1, kind=b.kind, torque_cap_Nm=b.torque_cap_Nm,
                        force_cap_N=b.force_cap_N, breaks_by=b.breaks_by, branch=b.branch_on_break) for b in st["bonds"]])
    seen, changes = set(), []
    for sk, rec in index["states"].items():
        c1 = rec["configuration"]
        for e in rec.get("next", []):
            c2 = index["states"].get(e["to"], {}).get("configuration")
            if c2 is None or c2 == c1:
                continue
            args = {k: v for k, v in e["args"].items() if k in ("k", "piece")}
            key = (c1, e["token"], json.dumps(args, sort_keys=True), e["branch"], c2)
            if key in seen:
                continue
            seen.add(key)
            P1, P2 = built[c1]["pieces"], built[c2]["pieces"]
            lineage, kept = [], []
            for q in P2:
                mq = mask(c2, q)
                for p in P1:
                    shared = float(w[mq & mask(c1, p)].sum())
                    if shared > 0.05:
                        lineage.append(dict(piece=q["name"], from_piece=p["name"], shared_g=round(shared, 3)))
                same = [p["name"] for p in P1 if p["name"] == q["name"] and np.array_equal(mask(c1, p), mq)
                        and p["meshes"] == q["meshes"] and abs(p["mass"]["mass_kg"] - q["mass"]["mass_kg"]) < 5e-5]
                if same:
                    kept.append(q["name"])
            m1 = sum(float(w[mask(c1, p)].sum()) for p in P1)
            m2 = sum(float(w[mask(c2, q)].sum()) for q in P2)
            b1 = {b["name"] for b in configs[c1]["bonds"]}
            b2 = {b["name"] for b in configs[c2]["bonds"]}
            n1, n2 = {p["name"] for p in P1}, {q["name"] for q in P2}
            reshaped = sorted((n1 & n2) - set(kept))       # same piece, material moved: the coat to half_a's cavity,
            #                                                torn flesh from half_b onto the seed
            changes.append(dict(id=f"chg{len(changes) + 1}", frm=c1, to=c2, token=e["token"], args=args,
                                branch=e["branch"], lineage=lineage, kept=kept, reshaped=reshaped,
                                created=sorted(n2 - n1), removed=sorted(n1 - n2),
                                broken=sorted(b1 - b2), formed=sorted(b2 - b1),
                                discarded_g=round(max(0.0, m1 - m2), 3)))
    initial = index["states"][T.state_key(T.INIT)]["configuration"]
    return dict(instance=inst.name, initial=initial, configurations=configs, changes=changes)


def _overlaps(T, inst, st):
    """Deepest penetration (mm) of each piece's voxels into another piece's collision compound, all pieces at rest in
    the asset frame (a solver reacts to depth, not to the volume share)."""
    from scipy.spatial import ConvexHull
    G = T.label_grid(inst.name)
    eqs = {p["name"]: [ConvexHull(h["vertices"]).equations for h in p.get("collision", [])] for p in st["pieces"]}
    out = {}
    for a in st["pieces"]:
        mask = T.region_mask(G, inst, a["region"])
        pts = G["P"][mask]
        X = np.hstack([pts, np.ones((len(pts), 1))])
        for b in st["pieces"]:
            if a["name"] == b["name"]:
                continue
            deep = 0.0
            for E in eqs[b["name"]]:
                d = X @ E.T                               # signed distances to the facets (< 0 inside)
                inside = (d <= 0).all(1)
                if inside.any():
                    deep = max(deep, float((-d[inside]).min(1).max()))
            out[f"{a['name']}|{b['name']}"] = deep * 1e3
    return out


def _ratios(g):
    tot = sum(g.values())
    return dict(seed=round(100 * (g["seed_core"] + g["testa"]) / tot, 1), skin=round(100 * g["skin"] / tot, 1),
                flesh=round(100 * (g["flesh"] + g["endocarp"]) / tot, 1))


def _git():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def _hashes(paths):
    return {str(p.name): hashlib.sha1(Path(p).read_bytes()).hexdigest()[:12] for p in paths}


def mjcf_check(name):
    """Compile every MJCF model (MuJoCo, no stepping) and record the result in the report."""
    import mujoco
    out = ROOT / "assets/food" / name / "sgt"
    rep = ROOT / "test_reports/avocado_sgt.json"
    res = json.loads(rep.read_text())
    ok, bad = 0, []
    for f in sorted(out.glob("*.xml")):
        try:
            m = mujoco.MjModel.from_xml_path(str(f))
            ok += 1
            assert m.nbody >= 2
        except Exception as e:  # noqa: BLE001 - every failure is reported
            bad.append(f"{f.name}: {str(e).splitlines()[0]}")
    res["mjcf_compile"] = dict(mujoco=mujoco.__version__, compiled=ok, failed=bad)
    rep.write_text(json.dumps(res, indent=1))
    print(f"MJCF: {ok} compiled with MuJoCo {mujoco.__version__}, {len(bad)} failed")
    for b in bad:
        print("  FAIL", b)
    return 1 if bad else 0


def changes_only(name):
    """Recompute sgt/changes.json from the package's index.json (pieces without collision compounds: fast)."""
    from food import avocado_sgt as T
    inst = T.load_instance(name)
    out = ROOT / "assets/food" / name / "sgt"
    index = json.loads((out / "index.json").read_text())
    built = {}
    for rec in index["states"].values():
        ck = rec["configuration"]
        if ck not in built:
            built[ck] = T.build_state(inst, frozenset(rec["fluents"]), with_compound=False)
    ch = structural_changes(T, inst, index, built)            # index = {instance, states}
    (out / "changes.json").write_text(json.dumps(ch, indent=1, default=float))
    print(f"changes: {len(ch['configurations'])} configurations, {len(ch['changes'])} structural changes -> "
          f"{out / 'changes.json'}")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "avocado_4"
    sys.exit(mjcf_check(name) if "--mjcf-check" in sys.argv else
             changes_only(name) if "--changes-only" in sys.argv else build(name))
