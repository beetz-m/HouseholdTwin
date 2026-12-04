"""GARMI's upper body on a compact omnidirectional platform, for the avocado meal at a single countertop.

Generates cram/robots/garmi_compact/garmi_compact.urdf from garmi_description's garmi.urdf (read-only, in the ROS
workspace):
  - keeps every link and joint name, so CRAM's Garmi class (semantic_digital_twin/robots/garmi.py) annotates it as is:
    lift (two prismatic joints), two FR3 arms with Franka hands, neck and head;
  - replaces the mecanum chassis (0.93 x 0.79 m body, side, end covers, lights, rockers, wheels, lidars) by a compact
    base the size of GARMI's riser plate (0.52 x 0.52 x 0.20 m, four omni wheels drawn as visuals only); the drive
    is CRAM's OmniDrive (a virtual planar joint), as for every mobile base in CRAM;
  - adds empty frames for the camera links a newer GARMI has and CRAM's garmi.srdf names;
  - adds the fingertip frames CRAM's Garmi class expects (left/right_fr3_{left,right}finger_tip) and that the installed
    garmi_description lacks: fixed, 0.045 m along the finger from its origin (the hand's TCP lies 0.1034 m, the finger
    origin 0.0584 m from the hand flange; Franka Hand data).
The compact base is a DESIGN choice of this twin (user decision 2026-11-28), not an existing GARMI variant.

    python cram/garmi_compact.py        (needs the ROS workspace with garmi_description)
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "robots"
VARIANTS = ("hybrid", "toolchanger", "hands")
FOURIER_PACKED = HERE / "robots" / "fourier_hand_6dof"   # the lab-data package garmi_hands_data.tar.gz (GPL-3, gitignored)
FOURIER = Path(os.environ.get("FOURIER_HAND_DIR") or (FOURIER_PACKED if FOURIER_PACKED.is_dir() else
               Path.home() / "WORK/WindRobotLibrary/vendor/rd/Wiki-GRx-Models/Dexterous_hand/fourier_hand_6dof"))
BASE_SIZE = (0.52, 0.52, 0.20)          # x, y, z of the compact base body (m)
RISER_Z = 0.21865                        # chassis_link -> riser_link in garmi.urdf (kept: the lift stands on the riser)
HIDE = {"chassis_link", "left_side_cover_link", "right_side_cover_link", "front_cover_link", "rear_cover_link",
        "front_lights_link", "rear_lights_link", "axle_link", "front_rocker_link", "rear_rocker_link",
        "front_left_wheel_link", "front_right_wheel_link", "rear_left_wheel_link", "rear_right_wheel_link",
        "lidar2d_0_link", "lidar2d_1_link", "mounting_plate_link", "cover_link"}
TIP_OFFSET = 0.045


def share(pkg):
    for root in os.environ.get("AMENT_PREFIX_PATH", "").split(":") + [str(Path.home() / "ros_ws/install"),
                                                                      str(Path.home() / "WORK/ros2_ws/install")]:
        p = Path(root) / "share" / pkg
        if p.is_dir():
            return p
    raise SystemExit(f"{pkg} not found: source the ROS workspace")


def sub(parent, tag, **attrib):
    e = ET.SubElement(parent, tag)
    for k, v in attrib.items():
        e.set(k, str(v))
    return e


def material(parent, name, rgba):
    m = sub(parent, "material", name=name)
    sub(m, "color", rgba=rgba)


def strip(links, names):
    for n in names:
        l = links[n]
        for tag in ("visual", "collision"):
            for e in l.findall(tag):
                l.remove(e)


def finray(links, side):
    """Fin Ray soft fingers on a Franka hand: 60 mm silicone wedges, 22 mm wide; finger joints and frames stay."""
    for f in (f"{side}_fr3_leftfinger", f"{side}_fr3_rightfinger"):
        strip(links, [f])
        l = links[f]
        for tag in ("visual", "collision"):
            e = sub(l, tag, name=f"finray_{tag}")
            sub(e, "origin", xyz="0 0.009 0.030", rpy="0 0 0")
            g = sub(e, "geometry")
            sub(g, "box", size="0.022 0.012 0.060")
            if tag == "visual":
                material(e, "finray_silicone", "0.30 0.55 0.85 1")


def hidden_fingers(links, side):
    """Tiny collision boxes (4 mm, no visual) on the hidden finger links: CRAM's gripper geometry (finger separation,
    facing points) is computed from the fingers' collision shapes and fails on empty ones."""
    for f in (f"{side}_fr3_leftfinger", f"{side}_fr3_rightfinger"):
        e = sub(links[f], "collision", name="hidden_finger_pad")
        sub(e, "origin", xyz="0 0.009 0.03", rpy="0 0 0")      # where the Fin Ray pad sits (CRAM picks the inner face)
        g = sub(e, "geometry")
        sub(g, "box", size="0.004 0.004 0.004")


def changer_plate(links, side):
    """A tool changer master plate (63 mm, 30 mm high) on the flange; the Franka hand loses its geometry (its links and
    finger joints stay in the chain: CRAM's Garmi class annotates them)."""
    strip(links, [f"{side}_fr3_hand", f"{side}_fr3_leftfinger", f"{side}_fr3_rightfinger"])
    hidden_fingers(links, side)
    l8 = links[f"{side}_fr3_link8"]
    for tag in ("visual", "collision"):
        e = sub(l8, tag, name=f"tool_changer_master_{tag}")
        sub(e, "origin", xyz="0 0 0.015", rpy="0 0 0")
        g = sub(e, "geometry")
        sub(g, "cylinder", radius="0.0315", length="0.030")
        if tag == "visual":
            material(e, "tool_changer_aluminium", "0.72 0.73 0.75 1")


def dexterous_hand(r, links, side):
    """A five-finger dexterous hand (Fourier 6-DoF hand: 5 fingers, 6 actuated joints, 11 with mimics; GPL-3,
    referenced in place, never copied into the twin: FOURIER_HAND_DIR, else the unpacked lab-data package
    cram/robots/fourier_hand_6dof/, else WindRobotLibrary's vendor/) on the FR3 flange through a 20 mm adapter, fingers along
    the flange's z; the Franka hand loses its geometry (links stay for CRAM's Garmi class)."""
    strip(links, [f"{side}_fr3_hand", f"{side}_fr3_leftfinger", f"{side}_fr3_rightfinger"])
    hidden_fingers(links, side)
    L = "L" if side == "left" else "R"
    src = FOURIER / "urdf" / f"fourier_{side}_hand_6dof.urdf"
    if not src.is_file():
        raise SystemExit(f"{src} missing: set FOURIER_HAND_DIR")
    h = ET.parse(src).getroot()
    mesh_dir = (FOURIER / "meshes" / "fourier_hand_6dof").resolve()
    for m in h.iter("mesh"):
        m.set("filename", "file://" + str(mesh_dir / Path(m.get("filename")).name))
    for e in list(h):
        if e.tag in ("link", "joint"):
            r.append(e)
    base = f"{L}_hand_base_link"
    l8 = links[f"{side}_fr3_link8"]
    e = sub(l8, "visual", name="hand_adapter")
    sub(e, "origin", xyz="0 0 0.010", rpy="0 0 0")
    g = sub(e, "geometry")
    sub(g, "cylinder", radius="0.0315", length="0.020")
    material(e, "hand_adapter", "0.20 0.20 0.22 1")
    j = sub(r, "joint", name=f"{side}_dexterous_hand_mount", type="fixed")
    sub(j, "parent", link=f"{side}_fr3_link8")
    sub(j, "child", link=base)
    sub(j, "origin", xyz="0 0 0.020", rpy=f"3.14159265 0 {'-0.7854' if side == 'left' else '0.7854'}")


def end_effectors(r, links, variant):
    """hybrid: left Fin Ray gripper, right tool changer; toolchanger: changers on both arms; hands: two dexterous hands
    (user decision 2026-11-28: all three, to compare them)."""
    if variant == "hybrid":
        finray(links, "left")
        changer_plate(links, "right")
    elif variant == "toolchanger":
        changer_plate(links, "left")
        changer_plate(links, "right")
    elif variant == "hands":
        dexterous_hand(r, links, "left")
        dexterous_hand(r, links, "right")


def main(variant):
    src = share("garmi_description") / "urdf/garmi.urdf"
    tree = ET.parse(src)
    r = tree.getroot()
    r.set("name", "garmi_compact")
    links = {l.get("name"): l for l in r.findall("link")}
    for n in HIDE:
        l = links.get(n)
        if l is None:
            continue
        for tag in ("visual", "collision"):
            for e in l.findall(tag):
                l.remove(e)
    # the compact base: one body on chassis_link, top flush with the riser plate
    ch = links["chassis_link"]
    sx, sy, sz = BASE_SIZE
    z0 = RISER_Z - sz / 2 - 0.0275 + 0.0                 # body centre so that its top meets the riser box's bottom
    for tag in ("visual", "collision"):
        e = sub(ch, tag, name=f"compact_base_{tag}")
        sub(e, "origin", xyz=f"0 0 {z0:.4f}", rpy="0 0 0")
        g = sub(e, "geometry")
        sub(g, "box", size=f"{sx} {sy} {sz}")
        if tag == "visual":
            material(e, "compact_base_shell", "0.92 0.92 0.90 1")
    for i, (x, y) in enumerate([(0.19, 0.19), (0.19, -0.19), (-0.19, 0.19), (-0.19, -0.19)]):
        v = sub(ch, "visual", name=f"omni_wheel_{i}")
        sub(v, "origin", xyz=f"{x} {y} 0.05", rpy="1.5708 0 0")
        g = sub(v, "geometry")
        sub(g, "cylinder", radius="0.05", length="0.04")
        material(v, "omni_wheel", "0.15 0.15 0.16 1")
    # fingertip frames
    for side in ("left", "right"):
        for f in ("leftfinger", "rightfinger"):
            name = f"{side}_fr3_{f}_tip"
            if name in links:
                continue
            l = sub(r, "link", name=name)
            e = sub(l, "collision", name="tip_pad")         # CRAM computes finger geometry from these shapes
            sub(e, "origin", xyz="0 0.009 0", rpy="0 0 0")  # on the finger's inner side, as a pad (a centred one
            g = sub(e, "geometry")                           # makes CRAM's opening come out as -4 mm)
            sub(g, "box", size="0.004 0.004 0.004")
            j = sub(r, "joint", name=f"{name}_joint", type="fixed")
            sub(j, "parent", link=f"{side}_fr3_{f}")
            sub(j, "child", link=name)
            sub(j, "origin", xyz=f"0 0 {TIP_OFFSET}", rpy="0 0 0")
            del l
    end_effectors(r, links, variant)

    # camera frames of a newer GARMI that CRAM's collision configuration (resources/collision_configs/garmi.srdf)
    # names; empty fixed frames here (no geometry, so no collisions), on the head and the wrists
    for name, parent in [("head_camera_mount", "head"), ("olive_camera_housing", "head"), ("olive_camera_link", "head"),
                         ("camera_d435i_left_link", "head"), ("camera_d435i_right_link", "head"),
                         ("left_fr3_wrist_camera_mount", "left_fr3_hand"), ("right_fr3_wrist_camera_mount", "right_fr3_hand")]:
        if name in links:
            continue
        sub(r, "link", name=name)
        j = sub(r, "joint", name=f"{name}_joint", type="fixed")
        sub(j, "parent", link=parent)
        sub(j, "child", link=name)
        sub(j, "origin", xyz="0 0 0", rpy="0 0 0")
    out = OUT_DIR / f"garmi_{variant}" / f"garmi_{variant}.urdf"
    r.set("name", f"garmi_{variant}")
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    out.write_text("<?xml version='1.0'?>\n<!-- GENERATED by cram/garmi_compact.py from garmi_description/urdf/garmi.urdf: "
                   "edit the script, not this file. -->\n" + ET.tostring(r, encoding="unicode"))
    print(out)


if __name__ == "__main__":
    import sys
    for v in (sys.argv[1:] or VARIANTS):
        main(v)
