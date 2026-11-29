"""Egg cracking scenario on GARMI in a generated scene (cram/scene_generator.py, task crack_eggs), step by step.
Step 1 (this version): PickUpEgg + TransportEgg - the egg hand (the carton's hand in the layout) takes egg_1 from the
carton from above at its equator, lifts it and carries it over the strike spot on the board, with collision avoidance
and the penetration monitor. Recorded live in CRAMERA with --live.

Honest scope: the grasp is KINEMATIC (the egg is attached to the tool frame when the hand is at the equator; the
fingers are not closed onto the shell yet, so no contact force is simulated); grip force and lift acceleration come
from the egg twin's corridor (food/egg_tasks.py PickUpEgg) and are not yet enforced by the motion.

    CRAMERA_DATA=cram/cramera_data_scenes cram/run_garmi.sh python cram/egg_scenario.py data/scenes/<layout>.json [--live PORT]
"""
import json
import runpy
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
layout = sys.argv[1]
LIVE = int(sys.argv[sys.argv.index("--live") + 1]) if "--live" in sys.argv else None
sys.argv = [str(HERE / "scene_world.py"), layout]              # build the scene and check it at rest
S = runpy.run_path(str(HERE / "scene_world.py"))
world, g, items, extra, top = S["world"], S["g"], S["items"], S["extra"], S["top"]

import numpy as np  # noqa: E402
import avocado_motions as M  # noqa: E402
import bws_physics  # noqa: E402
import counter_world as CW  # noqa: E402
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction  # noqa: E402
from plan_running import perform_steps  # noqa: E402

M.use_tool_convention("franka")
L = json.loads(Path(layout).read_text())
egg_hand = L["items"]["egg_carton"]["hand"]
GL, GR = CW.garmi_arms(g)
arm = GL if egg_hand == "left" else GR
held = []
k = types.SimpleNamespace(world=world, pr2=g, _held_bodies=lambda: held)
bws_physics.allow_structural_self_overlaps(k)
bws_physics.work_surface_margin(k)
mon = bws_physics.attach(k)
ext = []
if LIVE:
    from cramera_bridge.visualization import LiveVisualization
    viz = LiveVisualization(world=world, port=LIVE, read_ros_markers=False, read_robokudo_images=False).start()
    ext = [viz.progress()]
    print(f"live: http://127.0.0.1:8787/?layout=scene&live=http://127.0.0.1:{LIVE}", flush=True)
    time.sleep(8)

egg = extra[0]                        # a corner egg of the carton
p_egg = egg.global_pose.to_np()[:3, 3]
# the open hand spans ~110 mm over its fingers, the carton's eggs are 55 mm apart: with the fingers along a row they
# hit the neighbours. Turned 45 deg, the fingers of a corner egg point into the gaps between the eggs (~11 mm each).
c45, s45 = np.cos(np.radians(45)), np.sin(np.radians(45))
RZ45 = np.array([[c45, -s45, 0], [s45, c45, 0], [0, 0, 1.0]])
R_PICK = RZ45 @ np.asarray(M.TOP_ALONG_Y)
EQUATOR = 0.024                       # egg_3 (57 mm long): widest at ~0.42 of its length from the blunt base (DERIVED)
grasp = p_egg + np.array([0, 0, EQUATOR])
spot = L["items"]["strike_spot"]
over_spot = np.array([spot["x"], spot["y"], top + 0.04 + 0.03 + EQUATOR + 0.10])
log = []


def step(name, steps, ca=True):
    mon.step = name
    t0 = time.time()
    try:
        perform_steps(world, g, steps, collision_avoidance=ca, extensions=ext)
        r = "ok"
    except Exception as e:  # noqa: BLE001
        r = f"FAILED {type(e).__name__}: {str(e)[:160]}"
    log.append(dict(step=name, result=r, seconds=round(time.time() - t0, 1)))
    print(f"[{name}] {r}", flush=True)
    return r == "ok"


ok = step("open", [M.gripper(arm, True)], ca=False)
ok = ok and step("pre-grasp above egg_1", [M.move(world, arm, grasp + [0, 0, 0.10], R_PICK)])
import os  # noqa: E402
if os.environ.get("EGG_DEBUG"):
    tcp = arm.end_effector.tool_frame.global_pose.to_np()
    print("tcp", tcp[:3, 3].round(4), "z-axis", tcp[:3, 2].round(2), "egg base", p_egg.round(4))
    for b in g.bodies:
        nm = str(b.name.name)
        if ("left_fr3" if egg_hand == "left" else "right_fr3") in nm and ("finger" in nm or "hand" in nm):
            T = b.global_pose.to_np()
            try:
                bb = b.collision.as_bounding_box_collection_in_frame(world.root).bounding_box()
                box = (round(bb.min_x, 3), round(bb.max_x, 3), round(bb.min_y, 3), round(bb.max_y, 3),
                       round(bb.min_z, 3), round(bb.max_z, 3))
            except Exception as e:  # noqa: BLE001
                box = f"{type(e).__name__}: {[a for a in dir(bb) if not a.startswith('_')][:20]}"
            print(nm, T[:3, 3].round(4), "bbox x0 x1 y0 y1 z0 z1", box)
ok = ok and step("to the equator", [M.move(world, arm, grasp, R_PICK)])
if ok:
    import grip
    rec = grip.close_on(world, egg_hand, egg, grip.finger_axis(g, egg_hand), z=grasp[2], squeeze=0.0005,
                        force_N=5.0)          # inside the egg corridor 1-15 N (food/egg_tasks.py PickUpEgg; ILLUSTRATIVE)
    mon.step = "close on the egg"
    mon.check()
    rec["finger_distance_mm"] = grip.finger_contacts(world, g, egg_hand, egg)
    _tcp = [np.array(grasp, float)]

    def _recentre(v):                     # object compliance: it yields opposite to the hand's needed shift
        grip.shift_body(world, egg, -np.asarray(v))

    rec["settle"] = grip.settle(world, g, egg_hand, egg, grip.finger_axis(g, egg_hand), rec["finger_mm"] / 1e3,
                                rec["squeeze_mm"] / 1e3, _recentre)
    print("[settle]", rec["settle"]["final_mm"], "per finger", rec["settle"]["per_finger_mm"], flush=True)
    log.append(dict(step="close on the egg", result="ok" if rec["ok"] else "FAILED", grip=rec))
    print(f"[close on the egg] {rec}", flush=True)
    M.attach(world, egg, arm)
    held.append(egg)
    log.append(dict(step="grasp (attach after closing)", result="ok"))
ok = ok and step("lift", [M.move(world, arm, grasp + [0, 0, 0.12], R_PICK)])
ok = ok and step("carry over the strike spot", [M.move(world, arm, over_spot, M.TOP_ALONG_Y)])
ok = ok and step("lower to strike height", [M.move(world, arm, over_spot - [0, 0, 0.08], M.TOP_ALONG_Y)])
summ = mon.summary()
res = dict(layout=layout, design=L["design"], egg_hand=egg_hand, steps=log, physics=summ,
           status="SIMULATION (kinematic grasp; collision avoidance on for every arm motion)")
out = Path(layout).with_name(Path(layout).stem + "_egg_step1.json")
out.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(dict(steps=[(s["step"], s["result"][:60]) for s in log], violations=summ["violations"],
                      worst=summ["worst"][:3], allowed=summ["allowed_max_mm"]), indent=1, default=str))
if LIVE:
    print("holding the live scene", flush=True)
    while True:
        time.sleep(5)
