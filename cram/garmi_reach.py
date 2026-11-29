"""Reach of the compact GARMI at the counter (cram/counter_world.py), measured before laying out the items (isaac-twin
gotcha: guessed layouts fail as 'stopped approaching a goal'). For each arm and a grid of points 3 cm above the
countertop, and for the poses the avocado motions use (from above; knife flat), a kinematic MoveManipulator run from the
park pose: reached or not. Writes data/garmi_reach.json.

    cram/run_garmi.sh python cram/garmi_reach.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.robots.garmi import Garmi  # noqa: E402

import avocado_motions as M  # noqa: E402
from counter_world import COUNTER_FRONT_X, COUNTER_SIZE, COUNTER_TOP, counter_with_garmi, garmi_arms  # noqa: E402
from plan_running import perform_steps  # noqa: E402

X, Y = 2.4, 2.2
M.use_tool_convention("franka")
world = counter_with_garmi((X, Y))
g = Garmi.from_world(world)
g.mobile_base.full_body_controlled = False      # the base stands still while the arms work (else the planner drives it)
import os                                                       # noqa: E402
LIFT = os.environ.get("REACH_LIFT", "MID")
perform_steps(world, g, [ParkArmsAction(arms=g.all_arms), MoveTorsoAction(torso_state=getattr(TorsoState, LIFT))])
CA = os.environ.get("REACH_CA") == "1"           # the BWS rules (cram/bws_physics.py) with collision avoidance
if CA:
    import types
    import bws_physics
    kk = types.SimpleNamespace(world=world, pr2=g)
    bws_physics.allow_structural_self_overlaps(kk)
    bws_physics.allow_task_contacts(kk)
    bws_physics.work_surface_margin(kk)
out = []
xs = np.arange(COUNTER_FRONT_X + 0.08, COUNTER_FRONT_X + COUNTER_SIZE[0] - 0.05, 0.1)
ys = np.arange(Y - 0.65, Y + 0.66, 0.1)
if os.environ.get("REACH_GRID") == "work":       # the work region only (board, tool zone, staging): faster sweeps
    xs, ys = np.arange(COUNTER_FRONT_X + 0.08, COUNTER_FRONT_X + 0.50, 0.1), np.arange(Y - 0.55, Y + 0.56, 0.1)
t0 = time.time()
GL, GR = garmi_arms(g)
M.HOLD_LIFT[0] = os.environ.get("REACH_HOLD_LIFT") == "1"   # the arms alone: the planner may not lower the lift
ARMS = os.environ.get("REACH_ARMS", "right,left").split(",")   # one arm per run avoids the other arm's last pose
for arm_name, arm in (("right", GR), ("left", GL)):
    if arm_name not in ARMS:
        continue
    perform_steps(world, g, [ParkArmsAction(arms=g.all_arms)])    # the other arm parked, not left at its last target
    # the parked joint values, restored KINEMATICALLY before every target: a failed motion can leave the arm where the
    # next ParkArmsAction fails too, and every later point fails with it (left-arm sweep 2026-11-29: a cascade)
    park = [(c, float(c.position)) for c in world.connections
            if hasattr(c, "position") and "fr3_joint" in str(c.name) and "finger" not in str(c.name)]
    for x in xs:
        for y in ys:
            for orient, R in [o for o in (("from above", M.TOP_ALONG_Y), ("knife flat", M.KNIFE_FLAT))
                              if o[0] in os.environ.get("REACH_ORIENTS", "from above,knife flat").split(",")]:
                p = np.array([x, y, COUNTER_TOP + 0.08])
                try:
                    for c, v in park:
                        c.position = v
                    perform_steps(world, g, [M.move(world, arm, p, R)], collision_avoidance=CA)
                    T = arm.end_effector.tool_frame.global_pose.to_np()
                    err = float(np.linalg.norm(T[:3, 3] - p))
                    want = (np.asarray(R) @ M.TOOL_C)[:, 2]
                    ang = float(np.degrees(np.arccos(np.clip(T[:3, 2] @ want, -1, 1))))
                    ok = err < 0.01 and ang < 5.0
                except Exception:  # noqa: BLE001
                    ok, err, ang = False, None, None
                out.append(dict(arm=arm_name, x=round(float(x), 3), y=round(float(y), 3), orient=orient, ok=ok,
                                err_m=None if err is None else round(err, 4), angle_deg=None if ang is None else round(ang, 1)))
            print(arm_name, round(x, 2), [r["ok"] for r in out[-2 * len(ys):]][::2].count(True), "of", len(ys), flush=True)
Path(HERE.parent / "data").mkdir(exist_ok=True)
SUFFIX = ("" if "REACH_ARMS" not in os.environ else "_" + "_".join(ARMS)) + (
    "" if "REACH_TAG" not in os.environ else "_" + os.environ["REACH_TAG"])
(HERE.parent / ("data/garmi_reach_bws%s.json" % SUFFIX if CA else "data/garmi_reach%s.json" % SUFFIX)).write_text(json.dumps(dict(arms=ARMS,
                                                                   collision_avoidance=CA, counter_top=COUNTER_TOP, front_x=COUNTER_FRONT_X,
                                                                   board=(X, Y), torso=LIFT.lower(), lift_held=M.HOLD_LIFT[0], base="locked", criterion="TCP within 1 cm and 5 deg", points=out,
                                                                   seconds=round(time.time() - t0)), indent=1))
print("done", sum(r["ok"] for r in out), "of", len(out))
