"""Sandwich scenario on GARMI in a generated scene (cram/scene_generator.py, task make_sandwich), step by step.

Step 1: the holding hand takes the front bread slice from the rack from above by its top edge (pre-shaped to a 24 mm
opening so the fingers fit between the slices; fingers closed onto the slice and settled), lifts it out, carries it
upright over the board and lowers it until its edge is 1 cm above the board; laying it flat is EMULATED.

Step 2: the tool hand takes the butter knife from its holder (hybrid / toolchanger: as a changer tool; the coupling,
like every grasp here, is kinematic), dips it into the butter (3 mm deep, 30 mm drag), and spreads it over the slice in
two lanes of the blade's contact strip, each stroke in five measured segments; it re-dips when the knife is empty and
the slice is not yet covered (>= 95 % of the face with >= 0.3 mm), then lays the knife back. Coverage is the model
food/butter_spread.py over the EXECUTED knife positions and heights (tool frame and the knife's box read back after
every segment; no transfer where the blade is more than 1.5 mm above the crumb).

Motion and contacts (findings of this step, 2026-11-29):
  - every tool-hand motion avoids collisions of the hand AND the held knife (M.move(contact=False)); before, every
    motion in this twin allowed the end effector and what it holds to touch anything (CRAM's AllowCollisionForEndEffector),
    so the planner avoided only the arm links and the BWS monitor alone caught contacts;
  - the knife may touch only the food the current phase works on (the butter while dipping, the slice while stroking,
    nothing in transit: k.tool_food); a transit allowed to touch the slice cut its corner 9.7 mm deep;
  - contact moves use a 0.5 mm goal tolerance; with CRAM's default 5 mm the blade scattered -2.4 .. +3.0 mm around
    the commanded height, half the strokes did not touch, and mid-stroke it sagged 8.7 mm into the crumb;
  - the lift is held during the tool hand's motions, as in the reach maps the layout was made on.
Honest scope: kinematic grasps and coupling; deposit is a model, not contact mechanics; the knife moves level (no
blade tilt); the holding hand does not steady the slice (the slice is fixed in place); butter and bread parameters
ILLUSTRATIVE (food/butter_spread.py, food/loaf_models.py).

    CRAMERA_DATA=cram/cramera_data_sandwich cram/run_garmi.sh python cram/sandwich_scenario.py data/scenes/<layout>.json [--live PORT]
    SANDWICH_STEPS=1 (step 1 only), BUTTER_C (butter temperature, default 18), CONTACT_TOL, STROKE_SEGMENTS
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
    if r != "ok" and held:                     # what the held body is close to (diagnostic for a stall)
        from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix
        robot_ids = {id(b) for b in g.bodies}
        others = [b for b in world.bodies if b.has_collision() and id(b) not in robot_ids and b not in held]
        cm = CollisionMatrix({CollisionCheck.create_and_validate(h, o, 0.08) for h in held for o in others}
                             | {CollisionCheck.create_and_validate(h, o, 0.08) for h in held for o in g.bodies
                                if o.has_collision() and o not in held and "right" not in str(o.name.name)})
        hb = [b for b in g.bodies if b.has_collision() and b not in held and ("right_fr3" in str(b.name.name)
                                                                              or "right" in str(b.name.name) and "hand" in str(b.name.name))]
        cm = CollisionMatrix(set(cm.collision_checks) | {CollisionCheck.create_and_validate(h, o, 0.08) for h in hb for o in others}) \
            if hasattr(cm, "collision_checks") else cm
        res_ = world.collision_manager.collision_detector.check_collisions(cm)
        near_ = sorted(((round(1e3 * float(c.distance), 1), str(c.body_a.name.name), str(c.body_b.name.name))
                        for c in res_.contacts))[:6]
        print("   near:", near_, flush=True)
        log[-1]["near_mm"] = near_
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
spread = None
if ok and "2" in __import__("os").environ.get("SANDWICH_STEPS", "1,2"):
    # STEP 2: the tool hand takes the butter knife, dips into the butter, spreads it over the slice in lanes, re-dips
    # when the knife is empty and coverage is short, and puts the knife back. Coverage is food/butter_spread.py over
    # the EXECUTED knife positions (the tool frame read back after every stroke).
    import os
    from food import butter_spread as BS
    th = L["items"]["butter_knife"]["hand"]
    tarm = GR if th == "right" else GL
    knife = world.get_body_by_name("butter_knife")
    butter = world.get_body_by_name("butter_block")
    K_H = 0.02                                             # the knife's thickness (scene box)
    kc = knife.global_pose.to_np()[:3, 3]
    R_K = np.asarray(M.TOP_ALONG_Y)                        # approach from above; the knife stays level
    BLADE = 0.08                                           # contact strip centre: 80 mm from the grip towards +y
    BUTTER_C = float(os.environ.get("BUTTER_C", "18"))     # butter temperature (soft; fridge-cold: 4)

    def tcp(a):
        return a.end_effector.tool_frame.global_pose.to_np()[:3, 3].copy()

    couple = kc + np.array([0, 0, K_H / 2 + 0.002])
    # the lift is held during the tool hand's motions: the layout was made on reach maps measured with the lift held,
    # and near the body the planner otherwise lowers the lift until the torso meets the counter margin (stall)
    M.HOLD_LIFT[0] = os.environ.get("TOOL_HOLD_LIFT", "1") == "1"
    TF = set()                       # the food the knife may touch NOW: the butter while dipping, the slice while
    k.tool_food = lambda: TF         # stroking, nothing in transit (a transit allowed to touch the slice cut its corner)

    def touch(*names):
        TF.clear()
        TF.update(names)
        with world.modify_world():   # a model change: the collision matrix (and the allow rule) is recomputed
            pass
    ok = step("tool hand above the butter knife", [M.move(world, tarm, couple + [0, 0, 0.10], R_K)])
    ok = ok and step("down onto the knife", [M.move(world, tarm, couple, R_K)])
    if not ok:
        print("goal", couple.round(3), "tcp", tcp(tarm).round(3), flush=True)
        for b in list(g.bodies) + [knife, world.get_body_by_name("butter_knife_holder")]:
            nm = str(b.name.name)
            if b.has_collision() and (("right_fr3" in nm and ("finger" in nm or "hand" in nm)) or "butter_knife" in nm):
                x = b.collision.as_bounding_box_collection_in_frame(world.root).bounding_box()
                print(nm, [round(v, 3) for v in (x.min_x, x.max_x, x.min_y, x.max_y, x.min_z, x.max_z)], flush=True)
    if ok:                                                 # coupling / grasp: kinematic (a rigid attachment)
        M.attach(world, knife, tarm)
        held.append(knife)
        off = knife.global_pose.to_np()[:3, 3] - tcp(tarm)  # knife centre relative to the tool frame
        log.append(dict(step=f"take the butter knife ({'coupling' if L['design'] in ('hybrid', 'toolchanger') and th == 'right' else 'grasp'}, kinematic)", result="ok"))
        ok = step("lift the knife off its holder", [M.move(world, tarm, couple + [0, 0, 0.10], R_K, contact=False)])

    def knife_bottom():
        return float(knife.collision.as_bounding_box_collection_in_frame(world.root).bounding_box().min_z)

    def tcp_for(strip_xy, bottom_z):                       # tool frame that puts the strip centre / knife bottom there
        return np.array([strip_xy[0] - off[0], strip_xy[1] - BLADE - off[1], bottom_z + K_H / 2 - off[2]])

    bk = butter.global_pose.to_np()[:3, 3]
    b_top = bk[2] + float(L["items"]["butter_dish"]["top_m"] - 0.015) / 2
    blk = BS.Knife()
    butter_g = float(os.environ.get("BUTTER_G", "60"))     # butter in the dish (ILLUSTRATIVE)

    TOL_C = float(os.environ.get("CONTACT_TOL", "0.0005"))  # goal tolerance of contact moves (CRAM default 5 mm)
    DIP_ABOVE = float(os.environ.get("DIP_ABOVE", "0.10"))   # over the rack's slices (13 cm) beside the dish

    def dip(i):
        global ok
        a = tcp_for((bk[0] - 0.005, bk[1] + 0.015), b_top - 0.003)
        b = tcp_for((bk[0] + 0.02, bk[1] + 0.015), b_top - 0.003)
        cur = tcp(tarm)
        if cur[2] < a[2] + DIP_ABOVE - 0.01:               # up to transit height first, then across
            ok = ok and step(f"dip {i}: up to transit height",
                             [M.move(world, tarm, np.r_[cur[:2], a[2] + DIP_ABOVE], R_K, contact=False)])
        ok = ok and step(f"dip {i}: above the butter", [M.move(world, tarm, a + [0, 0, DIP_ABOVE], R_K, contact=False)])
        touch("butter_block")
        ok = ok and step(f"dip {i}: into the butter (3 mm)", [M.move(world, tarm, a, R_K, contact=False)])
        ok = ok and step(f"dip {i}: drag 30 mm through it", [M.move(world, tarm, b, R_K, contact=False)])
        ok = ok and step(f"dip {i}: out", [M.move(world, tarm, b + [0, 0, DIP_ABOVE], R_K, contact=False)])
        touch()
        if ok:
            got = blk.dip(butter_g)
            log.append(dict(step=f"dip {i}: butter on the knife (model)", result="ok", taken_g=got))

    strip = lambda t: (t[0] + off[0], t[1] + off[1] + BLADE)     # noqa: E731  executed strip centre
    sp = slice_.global_pose.to_np()[:3, 3]
    s_top = sp[2] + 0.006
    sl = BS.Slice((0.11, 0.11), (sp[0], sp[1]))
    lanes = [sp[1] - 0.03, sp[1] + 0.03]
    strokes, dips, li = [], 0, 0
    if ok:
        dips += 1
        dip(dips)
    while ok and sl.coverage() < 0.95 and len(strokes) < 8:
        if blk.carried_g < 0.3:
            if dips >= 3:
                break
            dips += 1
            dip(dips)
            continue
        y = min(lanes, key=lambda yl: float((sl.layer[:, np.abs(sl.Y[0] - yl) <= 0.03] >= BS.MIN_MM).mean()))
        p0 = tcp_for((sp[0] - 0.07, y), s_top + 0.001)
        p1 = tcp_for((sp[0] + 0.07, y), s_top + 0.001)
        n = len(strokes) + 1
        ok = ok and step(f"stroke {n}: over the lane (transit height)",
                         [M.move(world, tarm, p0 + [0, 0, DIP_ABOVE], R_K, contact=False)])
        ok = ok and step(f"stroke {n}: above the start", [M.move(world, tarm, p0 + [0, 0, 0.04], R_K, contact=False)])
        touch("bread_slice_1")
        ok = ok and step(f"stroke {n}: down to 1 mm over the crumb", [M.move(world, tarm, p0, R_K, contact=False, tol=TOL_C)])
        e = tcp(tarm)[2] - p0[2]
        if ok and abs(e) > 0.0005:                         # one correction on the measured height (closed loop)
            ok = step(f"stroke {n}: height correction {1e3 * e:+.1f} mm",
                      [M.move(world, tarm, p0 - [0, 0, e], R_K, contact=False, tol=TOL_C)])
        a0 = tcp(tarm)
        g0 = knife_bottom() - s_top
        SEG = int(os.environ.get("STROKE_SEGMENTS", "5"))  # short segments: the controller sags less over each
        r = dict(torn=False, deposited_g=0.0, segments=[])
        prev, gprev = a0, g0
        for j in range(1, SEG + 1):
            ok = ok and step(f"stroke {n}: segment {j}/{SEG}",
                             [M.move(world, tarm, p0 + (p1 - p0) * j / SEG, R_K, contact=False, tol=TOL_C)])
            if not ok:
                break
            cur, gcur = tcp(tarm), knife_bottom() - s_top
            rs = BS.stroke(sl, blk, strip(prev), strip(cur), BUTTER_C, gap_m=(gprev, gcur))
            r["deposited_g"] = round(r["deposited_g"] + rs["deposited_g"], 2)
            r["torn"] = r["torn"] or rs["torn"]
            r["segments"].append([round(1e3 * gprev, 1), round(1e3 * gcur, 1), rs["deposited_g"]])
            prev, gprev = cur, gcur
        ok = ok and step(f"stroke {n}: up", [M.move(world, tarm, p1 + [0, 0, 0.04], R_K, contact=False)])
        touch()
        if not ok:
            break
        r.update(carried_g=round(blk.carried_g, 2), coverage=round(sl.coverage(), 3), lane_y=round(float(y), 3),
                 gap_mm_range=[min(min(x[:2]) for x in r["segments"]), max(max(x[:2]) for x in r["segments"])])
        strokes.append(r)
        print(f"[stroke {n}] {r}", flush=True)
        if r["torn"]:
            break
    if sl.coverage() > 0:                                  # the layer as a visible body (its buttered extent, mean
        cov = sl.layer >= BS.MIN_MM                       # thickness; a display of the model state, not a collider)
        xs, ys = sl.X[cov], sl.Y[cov]
        th = max(float(sl.layer[cov].mean()) / 1e3, 0.0004)
        from semantic_digital_twin.world_description.geometry import Box, Scale
        from semantic_digital_twin.world_description.shape_collection import ShapeCollection
        from semantic_digital_twin.world_description.world_entity import Body
        from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
        from avocado_world import rgb_color
        lay = Body(name=PrefixedName("butter_layer"), visual=ShapeCollection([Box(
            origin=H.from_xyz_rpy(0, 0, 0), scale=Scale(float(xs.max() - xs.min()) + BS.CELL,
                                                        float(ys.max() - ys.min()) + BS.CELL, th),
            color=rgb_color(0.99, 0.88, 0.45))]))
        with world.modify_world():
            world.add_connection(FixedConnection(parent=world.root, child=lay, parent_T_connection_expression=H.from_xyz_rpy(
                float(xs.mean()), float(ys.mean()), s_top + th / 2 + 0.0002, reference_frame=world.root)))
    spread = dict(coverage=round(sl.coverage(), 3), butter_on_slice_g=round(sl.butter_g(), 2), dips=dips,
                  strokes=strokes, butter_C=BUTTER_C, target_mm=round(BS.TARGET_MM, 2),
                  status="coverage MODEL (food/butter_spread.py) over the executed knife path; deposit not contact "
                         "mechanics; knife level 1 mm over the crumb; slice fixed in place (the holding hand does "
                         "not steady it); butter knife taken kinematically")
    log.append(dict(step="spread (model)", result="ok" if ok and sl.coverage() >= 0.95 else
                    f"coverage {sl.coverage():.2f}", spread={k: v for k, v in spread.items() if k != "strokes"}))
    if ok:
        back = couple
        ok = step("knife back above its holder", [M.move(world, tarm, back + [0, 0, 0.10], R_K, contact=False)])
        ok = ok and step("lay it on the holder", [M.move(world, tarm, back, R_K, contact=False)])
        if ok:
            M.release(world, knife)
            held.remove(knife)
            log.append(dict(step="release the knife", result="ok"))
            ok = step("tool hand up", [M.move(world, tarm, back + [0, 0, 0.10], R_K, contact=False)])

summ = mon.summary()
res = dict(layout=layout, design=L["design"], hand=hand, steps=log, physics=summ, spread=spread,
           status="SIMULATION (kinematic grasp, emulated lay-flat; collision avoidance on for every arm motion)")
Path(layout).with_name(Path(layout).stem + "_sandwich_step1.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(dict(steps=[(s["step"], s["result"][:70]) for s in log], violations=summ["violations"],
                      worst=summ["worst"][:3]), indent=1, default=str))
if LIVE:
    print("holding the live scene", flush=True)
    while True:
        time.sleep(5)
