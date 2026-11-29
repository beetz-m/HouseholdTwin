"""Capability maps of GARMI at the counter, for the scene generator and the scene-arrangement knowledge base.

REACHABILITY (capability) MAP (Zacharias, Borst, Hirzinger, IROS 2007): for each voxel of the work volume, the share
of hand orientations (approach directions of the tool frame's z axis, 17 of the 26 cube directions that do not come
from below) for which the arm's inverse kinematics (CRAM's QP solver, joint limits, seeded from the parked arm) has a
solution: the reachability index. Robot-intrinsic: no collisions with the environment (the counter interaction is
checked by the scene check and the planner), one seed per target (local solutions: the index is a lower bound).
World z is absolute, so one map per lift serves every counter height.

PERCEIVABILITY MAP: for each voxel and the active head (pan o1_motor_1 +-1.57, tilt o1_motor_2 +-0.785 rad), the best
head pose that brings the point into the image (10 % border margin), and at it: distance, resolution (mm per pixel),
depth noise, the angle between the line of sight and the vertical, occlusion by the robot's own body (ray test, parked
arms). Per perception task, whether it can be accomplished there:
  detect      an avocado-sized object (65 mm) spans >= 20 px
  examine     size measurement: depth noise <= 2 mm and <= 2 mm per pixel (calibrated: RoboKudo's examine measured
              the avocado's length to 0.6 mm at ~0.8 m depth, 1.36 mm per pixel; rk_examine run 2026-11-29)
  inspect     look into a cavity facing up: examine + line of sight <= 45 deg from the vertical
Camera: GarmiCamera field of view 0.995 x 0.750 rad (CRAM); 640 px image width and the depth-noise model
sigma = 1.5e-3 z^2 (Kinect-class structured light) are ILLUSTRATIVE until the real camera is known.

    cram/run_garmi.sh python cram/capability_maps.py perceive [LIFT]     # ~1 min
    cram/run_garmi.sh python cram/capability_maps.py reach right|left [LIFT]   # ~20 min
"""
import json
import os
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
from semantic_digital_twin.robots.robot_parts import Camera  # noqa: E402
try:
    from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix as H  # noqa: E402
except ImportError:
    from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix as H  # noqa: E402

import counter_world as CW  # noqa: E402
from avocado_robokudo import place_head_camera  # noqa: E402
from plan_running import perform_steps  # noqa: E402

MODE = sys.argv[1]
ARM = sys.argv[2] if MODE == "reach" else None
LIFT = (sys.argv[3] if MODE == "reach" else (sys.argv[2] if len(sys.argv) > 2 else "MID")) if len(sys.argv) > (
    3 if MODE == "reach" else 2) else "MID"
OUT = HERE.parent / "data" / "capability"
OUT.mkdir(parents=True, exist_ok=True)
world = CW.counter_with_garmi((2.4, 2.2))
g = Garmi.from_world(world)
g.mobile_base.full_body_controlled = False
perform_steps(world, g, [ParkArmsAction(arms=g.all_arms), MoveTorsoAction(torso_state=getattr(TorsoState, LIFT))])
F = CW.COUNTER_FRONT_X
XS = np.round(np.arange(F + 0.04, F + 0.61, 0.05), 3)
YS = np.round(np.arange(2.2 - 0.65, 2.2 + 0.651, 0.05), 3)
ZS = np.round(np.arange(0.82, 1.201, 0.05), 3)                    # absolute: counters 0.80-0.95 + 0.25 above
meta = dict(lift=LIFT, counter_top_of_build=CW.COUNTER_TOP, front_x=F, base=CW.BASE_DX, xs=XS.tolist(), ys=YS.tolist(),
            zs=ZS.tolist(), generated_by="cram/capability_maps.py (edit the generator)")

if MODE == "reach":
    from semantic_digital_twin.spatial_computations.ik_solver import InverseKinematicsSolver
    GL, GR = CW.garmi_arms(g)
    arm = GR if ARM == "right" else GL
    root, tip = arm.root, arm.end_effector.tool_frame
    dirs = [np.array(d, float) / np.linalg.norm(d) for d in
            [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0) and k <= 0]]
    ik = InverseKinematicsSolver(world)
    vox, t0 = [], time.time()
    for x in XS:
        for y in YS:
            for z in ZS:
                ok = []
                for a in dirs:
                    xt = np.cross([0, 0, 1.0], a) if abs(a[2]) < 0.9 else np.array([0, 1.0, 0])
                    xt /= np.linalg.norm(xt)
                    T = np.eye(4)
                    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xt, np.cross(a, xt), a, (x, y, z)
                    try:
                        ik.solve(root, tip, H(data=T, reference_frame=world.root), max_iterations=300)
                        ok.append(1)
                    except Exception:  # noqa: BLE001
                        ok.append(0)
                vox.append(dict(x=float(x), y=float(y), z=float(z), index=round(sum(ok) / len(ok), 3), dirs=ok))
        print(ARM, LIFT, "x", x, f"{time.time() - t0:.0f}s", flush=True)
    res = dict(meta, kind="reachability", arm=ARM, directions=[d.round(3).tolist() for d in dirs], voxels=vox,
               solver="CRAM InverseKinematicsSolver (QP, joint limits), seed: parked arm, 300 iterations",
               status="SIMULATION (kinematic, no environment collision; lower bound: one seed)",
               seconds=round(time.time() - t0))
    (OUT / f"reach_{ARM}_{LIFT.lower()}.json").write_text(json.dumps(res))
    idx = np.array([v["index"] for v in vox])
    print("done", len(vox), "voxels, mean index", idx.mean().round(3), "reachable at all", (idx > 0).mean().round(3))
    sys.exit(0)

# --- perceivability
place_head_camera(world)
cam = next(iter(world.get_semantic_annotations_by_type(Camera)))
pan = next(c for c in world.connections if str(c.name).endswith("o1_motor_1"))
tilt = next(c for c in world.connections if str(c.name).endswith("o1_motor_2"))
HF, VF, WPX = 0.99483, 0.75049, 640
f_px = (WPX / 2) / np.tan(HF / 2)
P = np.array([(x, y, z) for x in XS for y in YS for z in ZS])
best = [None] * len(P)
ARMS_OUT = os.environ.get("PERCEIVE_ARMS_OUT") == "1"   # upper bound of a look posture: the arms never occlude
robot_ids = {id(b) for b in g.bodies if not (ARMS_OUT and "fr3" in str(b.name).lower())}
for pv in np.arange(-1.2, 1.201, 0.1):
    for tv in np.arange(-0.78, 0.781, 0.0785):
        pan.position, tilt.position = float(pv), float(tv)
        Tc = cam.root.global_pose.to_np()
        c = Tc[:3, 3]
        Q = (np.linalg.inv(Tc) @ np.c_[P, np.ones(len(P))].T)[:3].T          # optical frame: z forward
        inview = (Q[:, 2] > 0.05) & (np.abs(Q[:, 0] / Q[:, 2]) < 0.9 * np.tan(HF / 2)) & (
            np.abs(Q[:, 1] / Q[:, 2]) < 0.9 * np.tan(VF / 2))
        if not inview.any():
            continue
        cen = np.hypot(Q[:, 0] / Q[:, 2] / np.tan(HF / 2), Q[:, 1] / Q[:, 2] / np.tan(VF / 2))
        sel = np.where(inview)[0]
        world.__dict__.pop("ray_tracer", None)
        r = world.ray_tracer.ray_test(np.repeat(c[None], len(sel), 0), P[sel], multiple_hits=False)
        pts, ray_idx, bodies = (r.hit_points, r.ray_indices, r.bodies) if hasattr(r, "hit_points") else r
        occ = np.zeros(len(sel), bool)
        for hit, ri, b in zip(pts, ray_idx, bodies):
            if id(b) in robot_ids and np.linalg.norm(hit - c) < np.linalg.norm(P[sel[ri]] - c) - 0.01:
                occ[ri] = True
        for k, i in enumerate(sel):
            score = (0 if occ[k] else 1, -cen[i])
            if best[i] is None or score > best[i][0]:
                d = P[i] - c
                best[i] = (score, dict(pan=round(float(pv), 2), tilt=round(float(tv), 3), dist=round(float(
                    np.linalg.norm(d)), 3), depth=round(float(Q[i, 2]), 3), self_occluded=bool(occ[k]),
                    from_vertical_deg=round(float(np.degrees(np.arccos(-d[2] / np.linalg.norm(d)))), 1)))
vox = []
for (x, y, z), b in zip(P, best):
    v = dict(x=float(x), y=float(y), z=float(z), visible=bool(b is not None and not b[1]["self_occluded"]))
    if b:
        q = b[1]
        mmpx = 1e3 * q["depth"] / f_px
        sig = 1e3 * 1.5e-3 * q["depth"] ** 2
        v.update(q, mm_per_px=round(mmpx, 3), depth_noise_mm=round(sig, 2))
        v["detect"] = bool(v["visible"] and 65 / mmpx >= 20)
        v["examine"] = bool(v["visible"] and sig <= 2 and mmpx <= 2)
        v["inspect"] = bool(v["examine"] and q["from_vertical_deg"] <= 45)
    else:
        v.update(detect=False, examine=False, inspect=False)
    vox.append(v)
res = dict(meta, kind="perceivability", camera=dict(fov_rad=[HF, VF], width_px=WPX, f_px=round(float(f_px), 1),
           noise="sigma = 1.5e-3 z^2 m (ILLUSTRATIVE)", status="fov from CRAM's GarmiCamera; resolution ILLUSTRATIVE"),
           head=dict(pan=[-1.2, 1.2], tilt=[-0.78, 0.78]), voxels=vox,
           status="SIMULATION (kinematic head model, ray test against the robot's own meshes)")
res["arms_out_of_view"] = ARMS_OUT
(OUT / f"perceive_{LIFT.lower()}{'_armsout' if ARMS_OUT else ''}.json").write_text(json.dumps(res))
for t in ("visible", "detect", "examine", "inspect"):
    print(t, sum(v[t] for v in vox), "of", len(vox))
