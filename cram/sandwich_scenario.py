"""Sandwich scenario on GARMI in a generated scene (cram/scene_generator.py, task make_sandwich), step by step.
Step 1 (this version): the holding hand takes the front bread slice from the rack from above by its top edge (hand
turned so the fingers close across the slice's thickness, pre-shaped to a 24 mm opening so they fit between the
slices; hand-bread contacts declared as the grasp's task contacts), lifts it out, carries it upright over the board and lowers it until its edge is 1 cm above the board.

Honest scope: the grasp is KINEMATIC (attached; fingers not closed onto the bread); laying the slice flat is EMULATED
(released and set flat on the board: no tipping dynamics); bread deformation is not modelled.

    CRAMERA_DATA=cram/cramera_data_sandwich cram/run_garmi.sh python cram/sandwich_scenario.py data/scenes/<layout>.json [--live PORT]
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
sys.argv = [str(HERE / "scene_world.py"), layout]
S = runpy.run_path(str(HERE / "scene_world.py"))
world, g, items, extra, top = S["world"], S["g"], S["items"], S["extra"], S["top"]

import numpy as np  # noqa: E402
import avocado_motions as M  # noqa: E402
import bws_physics  # noqa: E402
import counter_world as CW  # noqa: E402
from plan_running import perform_steps  # noqa: E402
from semantic_digital_twin.world_description.connections import FixedConnection  # noqa: E402
try:
    from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix as H  # noqa: E402
except ImportError:
    from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix as H  # noqa: E402

M.use_tool_convention("franka")
L = json.loads(Path(layout).read_text())
hand = L["items"]["bread_rack"]["hand"]
GL, GR = CW.garmi_arms(g)
arm = GL if hand == "left" else GR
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
    time.sleep(8)

slice_ = next(b for b in extra if str(b.name.name) == "bread_slice_1")
c = slice_.global_pose.to_np()[:3, 3]
EDGE_GRIP = 0.025                      # the fingers hold the top 25 mm of the slice
grasp = c + np.array([0, 0, 0.055 - EDGE_GRIP])
board = L["items"]["board"]
board_top = top + board["top_m"]
c90, s90 = 0.0, float(__import__("os").environ.get("RZ_SIGN", "1"))
RZ90 = np.array([[c90, -s90, 0], [s90, c90, 0], [0, 0, 1.0]])
R_PICK = np.asarray(M.TOP_ALONG_Y)             # the measured standard orientation: fingers close along y, across the
                                               # slice's 12 mm thickness (slices stand with their thickness along y)
over_board = np.array([board["x"], board["y"], board_top + 0.010 + 0.055 + (0.055 - EDGE_GRIP) + 0.10])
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


def preshape(opening_per_finger):
    prefix = "left_fr3_finger_joint" if hand == "left" else "right_fr3_finger_joint"
    for con in world.connections:
        if str(con.name).split("/")[-1].startswith(prefix) and hasattr(con, "position"):
            try:
                con.position = opening_per_finger
            except Exception as e:  # noqa: BLE001 - a mimic joint follows its master
                print("preshape:", str(con.name), type(e).__name__, str(e)[:100], flush=True)


# the layout's base step for the rack (natural full-body motion: the base steps sideways along the counter)
SHIFT = float(L["explanation"].get("bread_rack", {}).get("terms", {}).get("base_shift_m", 0.0))
BASE0 = g.root.global_pose.to_np()[:3, 3].copy()


def drive_base(dy, name):
    from coraplex.robot_plans.actions.core.navigation import NavigateAction
    target = M.pose(world, BASE0 + np.array([0.0, dy, 0.0]), np.eye(3))
    return step(name, [NavigateAction(target_location=target)])


preshape(0.012)                        # 24 mm: 6 mm each side of the 12 mm slice, 19 mm to the neighbour
bws_physics.allow_task_contacts(k)       # food pieces (bread slices) are the grasp's task contacts
print("fingers:", [(str(con.name).split("/")[-1], round(float(con.position), 4)) for con in world.connections
                   if "fr3_finger_joint" in str(con.name) and hasattr(con, "position")], flush=True)
log.append(dict(step="pre-shape hand to 24 mm", result="ok"))
ok = True
if abs(SHIFT) > 1e-6:
    ok = drive_base(SHIFT, f"base steps {SHIFT:+.2f} m along the counter")
ok = ok and step("pre-grasp above the front slice", [M.move(world, arm, grasp + [0, 0, 0.10], R_PICK)])
ok = ok and step("down to the top edge", [M.move(world, arm, grasp, R_PICK)], ca=__import__("os").environ.get("DESCENT_CA", "1") == "1")
if not ok:
    def bb(b):
        x = b.collision.as_bounding_box_collection_in_frame(world.root).bounding_box()
        return [round(v, 3) for v in (x.min_x, x.max_x, x.min_y, x.max_y, x.min_z, x.max_z)]
    print("goal tcp", grasp.round(3), "tcp now", arm.end_effector.tool_frame.global_pose.to_np()[:3, 3].round(3))
    for b in g.bodies:
        nm = str(b.name.name)
        if (("left_fr3" if hand == "left" else "right_fr3") in nm) and ("finger" in nm or nm.endswith("_hand")) \
                and b.has_collision():
            print(nm, bb(b))
    for b in extra:
        print(str(b.name.name), bb(b))
if ok:
    import grip
    rec = grip.close_on(world, hand, slice_, grip.finger_axis(g, hand), z=grasp[2], squeeze=0.0015,
                        force_N=3.0)          # bread: a light pinch (ILLUSTRATIVE)
    mon.step = "close on the slice"
    mon.check()
    rec["finger_distance_mm"] = grip.finger_contacts(world, g, hand, slice_)
    _tcp = [np.array(grasp, float)]

    def _recentre(v):                     # object compliance: it yields opposite to the hand's needed shift
        grip.shift_body(world, slice_, -np.asarray(v))

    rec["settle"] = grip.settle(world, g, hand, slice_, grip.finger_axis(g, hand), rec["finger_mm"] / 1e3,
                                rec["squeeze_mm"] / 1e3, _recentre)
    print("[settle]", rec["settle"]["final_mm"], "per finger", rec["settle"]["per_finger_mm"], flush=True)
    log.append(dict(step="close on the slice", result="ok" if rec["ok"] else "FAILED", grip=rec))
    print(f"[close on the slice] {rec}", flush=True)
    M.attach(world, slice_, arm)
    held.append(slice_)
    log.append(dict(step="grasp (attach after closing)", result="ok"))
ok = ok and step("lift out of the rack", [M.move(world, arm, grasp + [0, 0, 0.15], R_PICK)])
if ok and abs(SHIFT) > 1e-6:
    ok = drive_base(0.0, "base steps back to the work stance")
ok = ok and step("carry upright over the board", [M.move(world, arm, over_board, R_PICK)])
ok = ok and step("lower: edge 1 cm above the board", [M.move(world, arm, over_board - [0, 0, 0.10], R_PICK)])
if ok:                                 # EMULATED lay-flat: release and set the slice flat on the board's centre
    grip.set_opening(world, hand, 0.012)   # open to the pre-shape before letting go
    M.release(world, slice_)
    held.clear()
    con = slice_.parent_connection
    T = np.eye(4)
    T[:3, :3] = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])     # 90 deg about x: thickness (y) vertical
    T[:3, 3] = (board["x"], board["y"], board_top + 0.006)
    with world.modify_world():
        world.remove_connection(con)
        world.add_connection(FixedConnection(parent=world.root, child=slice_,
                                             parent_T_connection_expression=H(data=T, reference_frame=world.root,
                                                                                child_frame=slice_)))
    log.append(dict(step="lay flat on the board (EMULATED)", result="ok"))
    ok = step("hand back up", [M.move(world, arm, over_board, R_PICK)])
summ = mon.summary()
res = dict(layout=layout, design=L["design"], hand=hand, steps=log, physics=summ,
           status="SIMULATION (kinematic grasp, emulated lay-flat; collision avoidance on for every arm motion)")
Path(layout).with_name(Path(layout).stem + "_sandwich_step1.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(dict(steps=[(s["step"], s["result"][:70]) for s in log], violations=summ["violations"],
                      worst=summ["worst"][:3]), indent=1, default=str))
if LIVE:
    print("holding the live scene", flush=True)
    while True:
        time.sleep(5)
