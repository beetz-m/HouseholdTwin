"""Closing a two-finger hand (Franka hand on GARMI) onto an object in the kinematic twin: the fingers move to the
object's width across the closing axis at the grasp height, minus a small squeeze, so the physics monitor sees a
grasp contact of that depth (bws_physics: a gripper with food within SQUEEZE_TOL is a grasp). The grip FORCE is a
commanded value from the item's model (e.g. the egg belief's corridor), recorded, not simulated: contact forces need
a physics engine (MuJoCo / Isaac), the next stage."""
from __future__ import annotations

import numpy as np


def _fingers(world, side):
    pre = f"{side}_fr3_finger_joint"
    return [c for c in world.connections if str(c.name).split("/")[-1].startswith(pre) and hasattr(c, "position")]


def set_opening(world, side, per_finger):
    for c in _fingers(world, side):
        try:
            c.position = float(per_finger)
        except Exception:  # noqa: BLE001 - a mimic joint follows its master
            pass


def width_across(world, body, axis, z=None, band=0.004):
    """the object's extent along the world axis (unit vector), from its collision mesh vertices (within +-band of
    the grasp height z if given)"""
    pts = []
    for shp in body.collision:
        try:
            pts.append(np.asarray(shp.mesh_in_frame(world.root).vertices))
        except Exception:  # noqa: BLE001
            continue
    if not pts:
        return None
    P = np.vstack(pts)
    if z is not None:
        sel = np.abs(P[:, 2] - z) <= band
        P = P[sel] if sel.sum() >= 3 else P
    d = P @ np.asarray(axis, float)
    return float(d.max() - d.min())


def close_on(world, side, body, axis, z=None, squeeze=0.0005, force_N=None):
    """close the fingers to the object's width along ``axis`` (minus ``squeeze`` per finger); returns a record"""
    w = width_across(world, body, axis, z)
    if w is None:
        return dict(ok=False, reason="no collision mesh to measure")
    per = max(0.0, w / 2 - squeeze)
    set_opening(world, side, min(per, 0.04))
    return dict(ok=w / 2 <= 0.04, width_mm=round(1e3 * w, 1), finger_mm=round(1e3 * per, 2),
                squeeze_mm=round(1e3 * squeeze, 2), commanded_force_N=force_N,
                status="kinematic closure; force commanded, not simulated")


def finger_axis(robot, side):
    """the closing axis in the world: from the right finger to the left finger"""
    pos = {}
    for b in robot.bodies:
        n = str(b.name.name)
        if n in (f"{side}_fr3_leftfinger", f"{side}_fr3_rightfinger"):
            pos[n.rsplit("_", 1)[1]] = b.global_pose.to_np()[:3, 3]
    v = pos["leftfinger"] - pos["rightfinger"]
    return v / np.linalg.norm(v)


def finger_contacts(world, robot, side, body, threshold=0.01):
    """signed distance (mm; negative: overlap) of each finger to the body, from the collision checker"""
    from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix
    fingers = [b for b in robot.bodies if str(b.name.name) in (f"{side}_fr3_leftfinger", f"{side}_fr3_rightfinger")]
    checks = {CollisionCheck.create_and_validate(f, body, threshold) for f in fingers}
    res = world.collision_manager.collision_detector.check_collisions(CollisionMatrix(checks))
    out = {}
    for c in res.contacts:
        f = c.body_a if c.body_a in fingers else c.body_b
        out[str(f.name.name).rsplit("_", 1)[1]] = round(1e3 * float(c.distance), 2)
    return out


def settle(world, robot, side, body, axis, per, squeeze, recentre, rounds=3, tol_mm=0.3):
    """Close-loop closure emulating a compliant hand: measure both finger distances, shift the hand along the closing
    axis by half the asymmetry (``recentre(shift_vector)`` moves the hand), then close so both are at -squeeze;
    repeat. Returns the final finger distances and the history."""
    hist = []
    for _ in range(rounds):
        d = finger_contacts(world, robot, side, body, threshold=0.02)
        if "leftfinger" not in d or "rightfinger" not in d:
            hist.append(dict(distances=d, note="a finger is more than 20 mm away"))
            break
        dl, dr = d["leftfinger"] / 1e3, d["rightfinger"] / 1e3
        hist.append(dict(per_finger_mm=round(1e3 * per, 2), distances_mm=d))
        if abs(dl + squeeze) * 1e3 <= tol_mm and abs(dr + squeeze) * 1e3 <= tol_mm:
            break
        # moving the hand by s along the axis (right -> left finger) changes dl by +s and dr by -s: equal gaps need
        # s = (dr - dl) / 2
        shift = (dr - dl) / 2
        if abs(shift) > 1e-4:
            recentre(np.asarray(axis) * shift)
        per = max(0.0, per - ((dl + dr) / 2 + squeeze))
        set_opening(world, side, min(per, 0.04))
    return dict(final_mm=finger_contacts(world, robot, side, body, threshold=0.02), per_finger_mm=round(1e3 * per, 2),
                rounds=hist)


def shift_body(world, body, v):
    """translate a free object (fixed to the world root) by v: the object's compliance (an egg in its carton hollow, a
    slice in the rack yields sideways when the first finger touches)"""
    from semantic_digital_twin.world_description.connections import FixedConnection
    try:
        from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix as H
    except ImportError:
        from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix as H
    T = body.global_pose.to_np().copy()
    T[:3, 3] += np.asarray(v, float)
    con = body.parent_connection
    parent = con.parent
    P = parent.global_pose.to_np()
    with world.modify_world():
        world.remove_connection(con)
        world.add_connection(FixedConnection(parent=parent, child=body, parent_T_connection_expression=H(
            data=np.linalg.inv(P) @ T, reference_frame=parent, child_frame=body)))
