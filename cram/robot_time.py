"""Robot time and effort of the avocado meal per robot variant, from the lab's scripted recordings.

A kinematic run says how long the computer took, not how long the robot would. Robot time is estimated here from
what the recording holds: the joint states and base pose per frame, and the wall-clock window of each lab command
(scene.json labSteps, written by avocado_lab.py --do since 2026-11-28).

  plan time                  sum over consecutive frames of the slowest joint's travel, max_j |dq_j| / v_j, with v_j the
                             joint velocity limits CRAM plans with (the recording's robot URDF: FR3 0.2 rad/s, GARMI lift
                             0.088 m/s, PR2 arms 0.15-1.0 rad/s, PR2 torso 0.013 m/s); the base at 0.5 m/s, 1.0 rad/s
                             (ILLUSTRATIVE). Straight segments between frames, no acceleration limits, no settling, no
                             perception or grasp time: the duration of the planned motions, not a robot-time prediction.
  hardware bound             the same with the hardware limits of the robot description (FR3 2.62-5.26 rad/s; GARMI
                             variants only: the PR2 description is a xacro): a LOWER BOUND on robot time.
  joint path                 summed |dq| over the arm joints (rad), lift travel (m), base travel (m)
  tool exchanges, base moves from the kitchen's logs (toolExchanges, baseMoves)

    python cram/robot_time.py [scene ...]     (default: the four <variant>_halve_pit recordings)
Writes data/robot_time.json and prints a table.
"""
from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCENES = HERE / "cramera_data_lab" / "scenes"
OUT = HERE.parent / "data" / "robot_time.json"
DESCRIPTION = HERE / "robots"
DEFAULT = ["garmi_hybrid_halve_pit", "garmi_toolchanger_halve_pit", "garmi_hands_halve_pit"]   # GARMI only (2026-11-28)
BASE_V, BASE_W = 0.5, 1.0           # m/s, rad/s (ILLUSTRATIVE)
SKIP = ("wheel", "finger", "caster", "gripper", "_hand_", "L_", "R_")   # passive or end-effector joints: not path effort


def limits(urdfs) -> dict:
    """joint name -> (velocity limit, type) from URDF files; mimic and screw joints left out (they follow others)"""
    v = {}
    for u in urdfs:
        for j in ET.parse(u).getroot().findall("joint"):
            lim = j.find("limit")
            if j.find("mimic") is not None or "screw" in j.get("name"):
                continue
            if lim is not None and lim.get("velocity") and j.get("type") in ("revolute", "prismatic", "continuous"):
                v[j.get("name").split("/", 1)[-1]] = (float(lim.get("velocity")), j.get("type"))   # bundle prefixes names
    return v


def yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def window_stats(traj, lim, i0, i1):
    frames, base = traj["frames"], traj["base"]
    t_fast = arm_path = lift = base_path = 0.0
    for i in range(max(i0, 1), i1 + 1):
        a, b = frames[i - 1], frames[i]
        worst = 0.0
        for name, q in b.items():
            short = name.split("/", 1)[-1]
            if short not in lim or name not in a or any(s in short for s in SKIP):
                continue
            vmax, kind = lim[short]
            d = abs(q - a[name])
            if kind == "continuous":
                d = abs((d + math.pi) % (2 * math.pi) - math.pi)
            worst = max(worst, d / vmax)
            if short.startswith("lift_") or short == "torso_lift_joint":
                lift += d
            elif kind != "prismatic":
                arm_path += d
        p, r = base[i - 1], base[i]
        dxy = math.hypot(r[0] - p[0], r[1] - p[1])
        dth = abs((yaw(r[3:7]) - yaw(p[3:7]) + math.pi) % (2 * math.pi) - math.pi)
        base_path += dxy
        worst = max(worst, dxy / BASE_V, dth / BASE_W)
        t_fast += worst
    return dict(time_s=round(t_fast, 1), joint_path_rad=round(arm_path, 2), lift_m=round(lift, 3),
                base_m=round(base_path, 3))


def analyse(name: str) -> dict:
    d = SCENES / name
    scene = json.loads((d / "scene.json").read_text())
    traj = json.loads((d / "trajectory.json").read_text())
    if not scene.get("labSteps"):
        raise SystemExit(f"{name}: no labSteps (recorded before 2026-11-28: rerun avocado_lab.sh --do ...)")
    variant = scene.get("robotVariant", "pr2")
    lim = limits([u for u in d.glob("*.urdf") if u.name != "environment.urdf"])
    hw_file = DESCRIPTION / f"garmi_{variant}" / f"garmi_{variant}.urdf"
    hw = limits([hw_file]) if variant != "pr2" and hw_file.is_file() else None
    at = traj["at"]
    steps = []
    for s in scene["labSteps"]:
        i0 = next((i for i, t in enumerate(at) if t >= s["t0"]), len(at) - 1)
        i1 = max((i for i, t in enumerate(at) if t <= s["t1"]), default=i0)
        w = window_stats(traj, lim, i0, i1)
        row = dict(command=s["command"], compute_s=round(s["t1"] - s["t0"], 1), frames=i1 - i0 + 1,
                   plan_s=w.pop("time_s"), **w)
        row["hw_bound_s"] = window_stats(traj, hw, i0, i1)["time_s"] if hw else None
        row["exchanges"] = sum(1 for e in scene.get("toolExchanges", []) if s["t0"] <= e["t"] <= s["t1"])
        row["base_moves"] = sum(1 for e in scene.get("baseMoves", []) if s["t0"] <= e["t"] <= s["t1"])
        row["status"] = s["status"]
        steps.append(row)
    total = {k: (None if any(r[k] is None for r in steps) else round(sum(r[k] for r in steps), 3))
             for k in COLS}
    return dict(scene=name, variant=variant, robot=scene.get("task", "").split(" prepares")[0],
                frames=len(at), steps=steps, total=total,
                exchange_log=[f"{e['side']}: {e['off']} -> {e['on']}" for e in scene.get("toolExchanges", [])])


COLS = ("compute_s", "plan_s", "hw_bound_s", "joint_path_rad", "lift_m", "base_m", "exchanges", "base_moves")


def main(names):
    rows = []
    for n in names:
        if not (SCENES / n / "scene.json").is_file():
            print(f"{n}: missing, skipped")
            continue
        rows.append(analyse(n))
    doc = dict(method=__doc__.split("\n\n")[1].strip(), base_limits=dict(v=BASE_V, w=BASE_W),
               status="DERIVED from kinematic recordings; durations of planned motions; base limits ILLUSTRATIVE",
               runs=rows)
    OUT.write_text(json.dumps(doc, indent=1))
    cols = COLS
    for r in rows:
        print(f"\n== {r['scene']} ({r['variant']}), {r['frames']} frames")
        print(f"   {'step':10s} " + " ".join(f"{c:>16s}" for c in cols))
        for s in r["steps"] + [dict(command="TOTAL", **r["total"])]:
            print(f"   {s['command']:10s} " + " ".join(f"{str(s[c]):>16}" for c in cols))
        if r["exchange_log"]:
            print("   exchanges: " + "; ".join(r["exchange_log"]))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
