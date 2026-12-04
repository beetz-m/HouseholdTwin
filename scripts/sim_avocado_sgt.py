"""Stepped MuJoCo checks of the avocado scene-graph template (CPU; MuJoCo 3.11 of cram-env).

  rest    every configuration in its resting layout on a board (food/sgt_writers.rest_layout): over 2 s no NaN, the
          solver adds no energy (kinetic + potential never rises above its start by more than 1 mJ), the pieces come
          to rest (max speed), the deepest contact penetration, nothing below the board, the welds (bonds) hold and
          none breaks under gravity.
  break   the bonds break at their capacity when the robot loads them, with food/sgt_writers.MujocoBondMonitor:
            twist   scored fruit, half_a held (welded to the world), a torque about the cut-plane normal ramped on
                    half_b: the half_b interface must break (not half_a's), at the applied torque ~ its capacity;
            lift    quartered fruit, seed held, a torque ramped on quarter 1: its bond breaks at its capacity;
            spoon   halves apart with the seed in half_a, half_a held, a pull on the seed along the cut normal: the
                    seed-half_a bond breaks at its force capacity;
            pit     the last quarter lifted off with the seed in it, the quarter held, a pull on the seed away from it:
                    the seed-quarter bond (PitQuarter) breaks at its force capacity.
Result: test_reports/avocado_sgt_sim.json.

    ~/.virtualenvs/cram-env/bin/python -I scripts/sim_avocado_sgt.py [avocado_4]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _Bond:
    def __init__(self, d):
        self.name, self.kind = d["name"], d["kind"]
        self.torque_cap_Nm, self.force_cap_N = d["torque_cap_Nm"], d["force_cap_N"]
        self.branch_on_break = d["branch"]


def load(xml, floor=True, hold=None, gravity=True):
    import mujoco
    sp = mujoco.MjSpec.from_file(str(xml))
    if floor:
        g = sp.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [0.5, 0.5, 0.01]
        g.friction = [0.6, 0.005, 0.0001]
    if hold:
        e = sp.add_equality()
        e.type = mujoco.mjtEq.mjEQ_WELD
        e.name1, e.name2 = hold, "world"
        e.objtype = mujoco.mjtObj.mjOBJ_BODY
    if not gravity:
        sp.option.gravity = [0, 0, 0]
    sp.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    m = sp.compile()
    return m, mujoco.MjData(m)


def body_bonds(rep_row):
    return [_Bond(b) for b in rep_row["bonds"]]


def rest(xml, row, seconds=3.0):
    import mujoco
    from food.sgt_writers import MujocoBondMonitor
    m, d = load(xml)
    mujoco.mj_forward(m, d)
    pos0 = {m.body(i).name: d.xpos[i].copy() for i in range(1, m.nbody)}
    mon = MujocoBondMonitor(m, dict(bonds=body_bonds(row)))
    deepest, E0, gain = 0.0, None, 0.0
    n_steps = int(seconds / m.opt.timestep)
    late = None
    for k in range(n_steps):
        if k == n_steps - int(0.5 / m.opt.timestep):
            late = d.xipos[1:].copy()
        mujoco.mj_step(m, d)
        mon.step(m, d, d.time)
        E = float(d.energy[0] + d.energy[1])
        E0 = E if E0 is None else E0
        gain = max(gain, E - E0)
        if d.ncon:
            deepest = max(deepest, float(-np.min(d.contact.dist[:d.ncon])))
    ok_num = bool(np.all(np.isfinite(d.qpos)))
    vmax = float(np.max(np.linalg.norm(d.xipos[1:] - late, axis=1)) / 0.5)   # centre-of-mass drift, m/s
    zmin = min(float(d.xipos[i][2]) for i in range(1, m.nbody))          # centres of mass
    # bonds: relative displacement of each bonded pair since t = 0 (a holding weld keeps it ~0)
    drift = {}
    for b in row["bonds"]:
        a, c = b["name"].split("_", 1)
        ia, ic = m.body(a).id, m.body(c).id
        drift[b["name"]] = float(np.linalg.norm((d.xpos[ic] - d.xpos[ia]) - (pos0[c] - pos0[a])) * 1e3)
    return dict(finite=ok_num, v_max=vmax, deepest_penetration_mm=deepest * 1e3, z_min_mm=zmin * 1e3,
                energy_gain_mJ=gain * 1e3,
                bond_drift_mm=drift, broken=mon.broken)


def ramp(xml, row, hold, load_body, axis, kind, cap, seconds=1.5, factor=3.0):
    """Ramp a pure torque (kind 'torque') or force ('force') on load_body about/along axis up to factor x cap;
    return what broke and the applied load at the break."""
    import mujoco
    from food.sgt_writers import MujocoBondMonitor
    m, d = load(xml, floor=False, hold=hold, gravity=False)
    mon = MujocoBondMonitor(m, dict(bonds=body_bonds(row)))
    bid = m.body(load_body).id
    mujoco.mj_forward(m, d)
    ax = d.xmat[bid].reshape(3, 3) @ (np.asarray(axis, float) / np.linalg.norm(axis))   # asset frame -> world
    n = int(seconds / m.opt.timestep)
    first = None
    for k in range(n):
        L = factor * cap * k / n
        d.xfrc_applied[:] = 0
        d.xfrc_applied[bid, 3:6 if kind == "torque" else 0:3] = 0
        if kind == "torque":
            d.xfrc_applied[bid, 3:6] = L * ax
        else:
            d.xfrc_applied[bid, 0:3] = L * ax
        mujoco.mj_step(m, d)
        br = mon.step(m, d, d.time)
        if br and first is None:
            first = dict(br[0], applied=L, applied_over_cap=L / cap)
            break
    return dict(cap=cap, first_break=first)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "avocado_4"
    import mujoco
    t0 = time.time()
    rep = json.loads((ROOT / "test_reports/avocado_sgt.json").read_text())
    man = json.loads((ROOT / "cram/meshes" / name / "manifest.json").read_text())
    n1 = np.asarray(man["cut_normal"], float)
    n2 = np.array([-n1[1], n1[0], 0.0])
    sgt = ROOT / "assets/food" / name / "sgt"
    out = dict(mujoco=mujoco.__version__, rest={}, breaks={}, problems=[])
    for row in rep["configurations"]:
        r = rest(sgt / f"{row['key']}.xml", row)
        out["rest"][row["key"]] = r
        if not r["finite"]:
            out["problems"].append(f"{row['key']}: NaN")
        if r["energy_gain_mJ"] > 1.0:
            out["problems"].append(f"{row['key']}: the solver adds energy ({r['energy_gain_mJ']:.2f} mJ)")
        if r["z_min_mm"] < 0.0:
            out["problems"].append(f"{row['key']}: a piece's centre of mass is below the board ({r['z_min_mm']:.1f} mm)")
        if r["v_max"] > 0.005:
            out["problems"].append(f"{row['key']}: not at rest after 3 s (centre of mass drifts {r['v_max'] * 1e3:.1f} mm/s)")
        if r["deepest_penetration_mm"] > 2.0:
            out["problems"].append(f"{row['key']}: contact penetration {r['deepest_penetration_mm']:.2f} mm")
        if r["broken"]:
            out["problems"].append(f"{row['key']}: bond broke under gravity: {[b['bond'] for b in r['broken']]}")
        if any(v > 1.0 for v in r["bond_drift_mm"].values()):
            out["problems"].append(f"{row['key']}: a bond drifts > 1 mm at rest {r['bond_drift_mm']}")
    rows = {tuple(r["fluents"]): r for r in rep["configurations"]}

    def find(must, mustnot=()):
        for f, r in rows.items():
            if all(x in f for x in must) and not any(x in f for x in mustnot):
                return r
    cases = [
        ("twist", find(["Scored(Avocado)", "Whole(Avocado)"], ["PartlyScored(Avocado)", "Quartered(Avocado)",
                                                               "PartlyQuartered(Avocado)"]),
         "HalfA", "HalfB", n1, "torque", "Seed_HalfB"),
        ("lift", find(["Quartered(Avocado)"], ["Lifted(Q1)"]), "Seed", "Q1", n2, "torque", "Seed_Q1"),
        ("spoon", find(["Apart(HalfA,HalfB)", "SeedIn(HalfA)"], ["Sliced(HalfB)"]), "HalfA", "Seed", n1, "force",
         "Seed_HalfA"),
        ("pit", find(["SeedIn(Q4)"], ["Peeled(Q1)", "Peeled(Q2)", "Peeled(Q3)"]), "Q4", "Seed", n1 + n2, "force",
         "Seed_Q4"),                                     # quarter 4 is (-n1, -n2): the seed leaves along +(n1 + n2)
    ]
    for label, row, hold, body, axis, kind, expect in cases:
        if row is None:
            out["problems"].append(f"{label}: no configuration found")
            continue
        b = next(x for x in row["bonds"] if x["name"] == expect)
        cap = b["torque_cap_Nm"] if kind == "torque" else b["force_cap_N"]
        res = ramp(sgt / f"{row['key']}.xml", row, hold, body, axis, kind, cap)
        res.update(config=row["key"], expected_bond=expect, kind=kind)
        out["breaks"][label] = res
        fb = res["first_break"]
        if fb is None:
            out["problems"].append(f"{label}: nothing broke up to 3 x capacity")
        elif fb["bond"] != expect:
            out["problems"].append(f"{label}: {fb['bond']} broke first, expected {expect}")
        else:
            at_bond = fb["T_Nm"] / cap if kind == "torque" else fb["F_N"] / cap
            res["bond_load_over_cap"] = at_bond
            if not 0.9 <= at_bond <= 1.3:
                out["problems"].append(f"{label}: the bond broke at {at_bond:.2f} x its capacity")
            if label != "lift" and not 0.8 <= fb["applied_over_cap"] <= 1.25:
                out["problems"].append(f"{label}: broke at {fb['applied_over_cap']:.2f} x the applied capacity")
            # lift: the neighbouring quarters' contacts share the applied torque, so the applied ratio is > 1
    out["seconds"] = round(time.time() - t0, 1)
    (ROOT / "test_reports/avocado_sgt_sim.json").write_text(json.dumps(out, indent=1, default=float))
    worst = max(out["rest"].values(), key=lambda r: r["deepest_penetration_mm"])
    print(f"rest: {len(out['rest'])} configurations, deepest penetration {worst['deepest_penetration_mm']:.2f} mm, "
          f"max end speed {max(r['v_max'] for r in out['rest'].values()):.4f}")
    for k, v in out["breaks"].items():
        fb = v["first_break"]
        print(f"{k}: expected {v['expected_bond']} (cap {v['cap']:.4g}) -> " +
              (f"{fb['bond']} broke at {fb['applied_over_cap']:.2f} x cap (F {fb['F_N']:.3g} N, T {fb['T_Nm']:.3g} N m)"
               if fb else "no break"))
    print(f"{len(out['problems'])} problems ({out['seconds']} s)")
    for p in out["problems"][:20]:
        print("  PROBLEM", p)
    return 1 if out["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
