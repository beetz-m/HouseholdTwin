"""Egg cracking scenario on GARMI in a generated scene (cram/scene_generator.py, task crack_eggs), step by step.
Step 2: CrackEgg - the egg turned 45 deg (horizontal is not reachable low over the board), struck on the board at the
speed chosen by mental simulation over 30 possible eggs (scripts/egg_strike_speed.py: 0.5 m/s, 75 % clean openings),
outcome from the crack model with the egg's hidden truth (food/egg_crack.py), retried 15 % faster if intact; on a
crack carried over the catch cup and opened (EMULATED: the two-hand opening is the hard step), a shard fished out.
Step 1: PickUpEgg + TransportEgg - the egg hand (the carton's hand in the layout) takes egg_1 from the
carton from above at its equator, lifts it and carries it over the strike spot on the board, with collision avoidance
and the penetration monitor. Recorded live in CRAMERA with --live.

Honest scope: the grasp is KINEMATIC (the egg is attached to the tool frame when the hand is at the equator; the
fingers are not closed onto the shell yet, so no contact force is simulated); grip force and lift acceleration come
from the egg twin's corridor (food/egg_tasks.py PickUpEgg) and are not yet enforced by the motion.

    CRAMERA_DATA=cram/cramera_data_scenes cram/run_garmi.sh python cram/egg_scenario.py data/scenes/<layout>.json [--live PORT]
"""
import json
import os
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
# where the fingers hold the egg, above its base: higher than the equator (24 mm, widest) so the shell protrudes below
# the fingertips (which reach ~15 mm past the TCP) when the egg is turned to strike: at 24 mm a finger hit the board
# 34 mm: 2.1 mm short, 42 mm: 2.1 mm, 46 mm (81 % of the 57 mm egg): the shell protrudes 7 mm. Near the pointed end
# the egg tapers: whether it slips along its axis is NOT modelled (kinematic grasp) - an open risk
EQUATOR = float(os.environ.get("EGG_GRIP_HEIGHT", "0.046"))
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
# ---- step 2: CrackEgg - turn the egg so its equator faces down, strike the board at the speed chosen by mental
# simulation, outcome from the crack model with the egg's hidden truth; on a crack, open it over the catch cup (EMULATED)
import os  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
sys.path.insert(0, str(HERE.parent))
from food import egg_crack as EC  # noqa: E402
from food.dynamics import EggTruth  # noqa: E402
from food.egg import Egg  # noqa: E402
TILT = float(os.environ.get("TURN_DEG", "45"))   # a horizontal egg (90) is not reachable low over the board: 45 deg
POLAR = abs(TILT)                      # the shell is struck at the polar angle equal to the tilt (90 equator, 0 pole)
sim = json.loads((HERE.parent / ("data/egg_strike_speed_oak_board_pop.json" if POLAR == 90 else
                                 f"data/egg_strike_speed_oak_board_pop_polar{int(POLAR)}.json")).read_text())
V0 = sim["best"]["v"]                  # chosen over 30 possible eggs (the robot does not know this egg's shell)
board_top = top + L["items"]["board"]["top_m"]
R_STRIKE = Rotation.from_rotvec(np.radians(TILT) * grip.finger_axis(g, egg_hand)).as_matrix() @ R_PICK
R_EQ = 0.021                           # egg_3: radius at the equator (42.5 mm measured across the fingers)
strike_xy = np.array([spot["x"], spot["y"]])
contact = np.r_[strike_xy, board_top + R_EQ]
truth = EggTruth(Egg(3), Egg(3).V_outer * 1087)
rng = np.random.default_rng(int(os.environ.get("EGG_SEED", "0")))
outcome = None
ok = ok and step(f"turn the egg {TILT:+.0f} deg", [M.move(world, arm, contact + [0, 0, 0.06], R_STRIKE)])
if ok:                                 # the contact height from the held shell's lowest point after the turn
    low = min(float(np.asarray(shp.mesh_in_frame(world.root).vertices)[:, 2].min()) for shp in egg.collision)
    hand_low = min(float(np.asarray(shp.mesh_in_frame(world.root).vertices)[:, 2].min())
                   for b in g.bodies if b.has_collision() and str(b.name.name).startswith(f"{egg_hand}_fr3_")
                   for shp in b.collision)
    protrusion = hand_low - low
    log.append(dict(step="shell protrudes below the hand", result="ok" if protrusion > 0.003 else "FAILED",
                    protrusion_mm=round(1e3 * protrusion, 1)))
    print(f"[shell below the hand] {1e3 * protrusion:.1f} mm", flush=True)
    if protrusion <= 0.003:
        ok = False
    tcp_z = arm.end_effector.tool_frame.global_pose.to_np()[2, 3]
    contact = np.r_[strike_xy, tcp_z - (low - board_top)]
    log.append(dict(step="contact height from the shell", result="ok", lowest_point_above_board_mm=round(
        1e3 * (low - board_top), 1)))
v = V0
for attempt in range(3 if ok else 0):
    ok = step(f"strike {attempt + 1} at {v:.2f} m/s (commanded)", [M.move(world, arm, contact, R_STRIKE)])
    if not ok:
        break
    r = EC.strike(truth, v, {"kind": "flat", "surface": "oak_board"}, rng, polar=np.radians(POLAR))
    outcome = dict(attempt=attempt + 1, v=round(v, 3), polar_deg=POLAR, state=r.state, F_peak_N=round(r.F_peak, 1),
                   F_crack_N=round(r.F_crack, 1), shards_inside=r.shards_inside)
    log.append(dict(step=f"strike outcome {attempt + 1}", result=r.state, crack_model=outcome))
    print(f"[strike outcome] {outcome}", flush=True)
    ok = step("back up", [M.move(world, arm, contact + [0, 0, 0.06], R_STRIKE)])
    if r.state in ("check", "cracked_open", "shattered"):
        break
    v *= 1.15                          # recovery (food/egg_tasks.py CrackEgg failures): a little faster
if ok and outcome and outcome["state"] in ("check", "cracked_open"):
    cup = L["items"]["cup"]
    over_cup = np.array([cup["x"], cup["y"], top + cup["top_m"] + 0.04 + 0.06])
    ok = step("over the catch cup", [M.move(world, arm, over_cup, R_STRIKE)])
    if ok:                             # EMULATED opening (two hands pull the halves apart: the hard step, not modelled)
        good, yolk, shards = EC.open_up(truth, rng, age_days=Egg(3).p.get("age_days", 7.0))
        M.release(world, egg)
        held.clear()
        from egg_kitchen import _mesh_body, _place, half_shell_mesh  # noqa: E402
        with world.modify_world():
            world.remove_kinematic_structure_entity(egg) if hasattr(world, "remove_kinematic_structure_entity") \
                else None
        wb = L["items"]["waste_bowl"]
        for i, dy in enumerate((-0.02, 0.02)):
            T = np.eye(4)
            T[:3, 3] = (wb["x"], wb["y"] + dy, top + 0.004)
            _place(world, _mesh_body(f"egg_1_half_{i + 1}", half_shell_mesh(3), (0.93, 0.91, 0.86)), T)
        T = np.eye(4)
        T[:3, 3] = (cup["x"], cup["y"], top + cup["top_m"] - 0.08 + 0.004)
        yolk_path = str(HERE / "meshes" / "yolk.stl")
        _place(world, _mesh_body("egg_1_contents", yolk_path,
                                 (0.98, 0.72, 0.10) if yolk == "whole" else (0.95, 0.80, 0.40), collision=False), T)
        log.append(dict(step="open over the cup (EMULATED)", result="ok" if good else "FAILED",
                        open_up=dict(ok=bool(good), yolk=yolk, shards_in_cup=int(shards))))
        print(f"[open over the cup] ok={good} yolk={yolk} shards in cup={shards}", flush=True)
        if shards:                     # scoop the shard out with a half shell (EMULATED; food/egg_crack.py fish_out)
            left_ = EC.fish_out(shards, rng)
            log.append(dict(step="fish the shell piece out with a half shell (EMULATED)",
                            result="ok" if left_ == 0 else "FAILED", shards_left=int(left_)))
            print(f"[fish out] shards left in the cup: {left_}", flush=True)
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
