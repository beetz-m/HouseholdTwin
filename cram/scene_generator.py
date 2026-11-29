"""Scene generator for meal-preparation episodes: a FIXED counter, a ROBOT specification and a selection of TASKS in;
the robot's layout of the items (with the reasons for every placement) and the scene out.

    python3 cram/scene_generator.py --design hybrid --tasks avocado_prep,lemon_wedges --counter-top 0.80

Steps:
  1. requirements of the tasks (cram/meal_tasks.py): items, using hands, uses, holders, board budget
  2. working height (heuristic P13): for the counter's fixed height, the lift setting whose measured reach (sweep
     cram/working_height_sweep.sh, collision avoidance on) is largest; the camera at that stance
  3. the board where both hands reach most of its cutting area (P1, P11)
  4. the other items, one by one in order of priority: HARD constraints (on the counter, out of the free front strip,
     gap >= 5 cm to every placed item (P4), reachable by every hand that uses it, visible from the camera and not
     hiding a placed item (P2), the approach side free for side approaches (P14)), then the heuristics as a score
     (distance to the work place weighted by uses (P3, motion economy), the using hand's side (P6), tall items
     outwards (P12), approach observability (P14)); every placement records the candidates it rejected and why
  5. layout JSON (data/scenes/<name>.json) + top view (PNG); the CRAM scene: cram/scene_world.py

Reach: the right arm's measured map; the left arm's map MIRRORED about the robot's axis (symmetric arms; its own
measurement waits for a collision-free start posture) and labelled so. A point outside a map is UNKNOWN, not out of
reach; the generator never places an item where its using hand's reach is unknown unless nothing else fits, and then
says so.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import meal_tasks as MT  # noqa: E402
import scene_templates as ST  # noqa: E402

ROOT = HERE.parent
DATA = ROOT / "data"
GAP = 0.05                  # P4 planner margin between objects
FRONT_STRIP = 0.04          # P8 the counter's front strip stays free
SIDE_CLEAR = 0.08           # P14 free strip on the approach side of a side-grasped item
STATION_TOP = 0.17          # tool-changer station height (ILLUSTRATIVE)
W = dict(dist=1.0, side=0.6, height=0.8, observe=0.3, dexterity=0.5, step_back=2.0, base_shift=3.0)
# base motion: allowed and wanted, costlier than arm motion (user decision 2026-11-29); sideways along the counter
MAX_BASE_SHIFT = 0.2
# which hands grasp objects directly in each GARMI design (hybrid: the right arm carries a tool changer, it holds tools,
# grasping needs the gripper module coupled first; toolchanger: both arms couple modules; hands: both)
GRASP_HANDS = {"hybrid": ("left",), "toolchanger": ("left", "right"), "hands": ("left", "right")}
BASE_SHIFTS = (0.0, 0.1, -0.1, 0.2, -0.2)
MIN_INDEX = 0.2 
# hard: a pick from above must lie this far behind the counter front - nearer the body the planner lowers the lift and
# the torso meets the counter (sandwich step 1, 2026-11-29: the bread rack at +0.18 m stalled, at +0.28 m it worked;
# DERIVED from one experiment, to be replaced by reach maps measured with the lift locked)
MIN_PICK_DEPTH = float(__import__("os").environ.get("MIN_PICK_DEPTH", "0.25"))
            # hard: reachability index of the using hand at the item (share of 17 approach directions)    # heuristic weights (stage 1; to be tuned by stage 2 episodes)


class Counter:
    """the fixed counter, in the robot's world frame (x away from the robot, y to its left)"""
    def __init__(self, front_x=2.20, depth=0.65, width=1.40, centre_y=2.2, top=0.90):
        self.front_x, self.depth, self.width, self.cy, self.top = front_x, depth, width, centre_y, top

    def contains(self, fp, margin=0.02):
        x0, x1, y0, y1 = bbox(fp)
        return (x0 >= self.front_x + FRONT_STRIP and x1 <= self.front_x + self.depth - margin and
                y0 >= self.cy - self.width / 2 + margin and y1 <= self.cy + self.width / 2 - margin)


def bbox(fp):
    k, x, y, p = fp
    return (x - p[0], x + p[0], y - p[0], y + p[0]) if k == "circle" else (x - p[0] / 2, x + p[0] / 2, y - p[1] / 2,
                                                                          y + p[1] / 2)


def gap(a, b):
    ax0, ax1, ay0, ay1 = bbox(a)
    bx0, bx1, by0, by1 = bbox(b)
    if a[0] == "circle" and b[0] == "circle":
        return math.hypot(a[1] - b[1], a[2] - b[2]) - a[3][0] - b[3][0]
    dx, dy = max(bx0 - ax1, ax0 - bx1), max(by0 - ay1, ay0 - by1)
    return math.hypot(max(dx, 0), max(dy, 0)) if (dx > 0 or dy > 0) else max(dx, dy)


def inside(fp, x, y):
    k, cx, cy, p = fp
    return math.hypot(x - cx, y - cy) <= p[0] if k == "circle" else abs(x - cx) <= p[0] / 2 and abs(y - cy) <= p[1] / 2


def inspectable_share(lift, top):
    f = DATA / "capability" / f"perceive_{lift.lower()}.json"
    if not f.is_file():
        return 0.0
    vs = [v for v in json.loads(f.read_text())["voxels"] if abs(v["z"] - (top + 0.02)) < 0.026]
    return sum(v["inspect"] for v in vs) / max(len(vs), 1)


class Reach:
    """measured reach (planner, collision avoidance) for one counter height; the lift: among those reaching at least
    80 % of the best, the one under which most of the counter can be inspected (P13: seeing and reaching);
    left = mirrored right about the base axis"""
    def __init__(self, top):
        cands = []
        files = sorted(DATA.glob("garmi_reach_bws_right_top*.json"))
        held = [f for f in files if f.stem.endswith("_held")]
        if held:                      # measured with the lift held (the arms alone): these supersede the older maps
            files = held
        for f in files:
            tag = f.stem.split("_right_")[1]
            h = int(tag[3:6]) / 100
            d = json.loads(f.read_text())
            n = sum(p["ok"] for p in d["points"] if p["orient"] == "from above")
            cands.append((abs(h - top), n, tag, d))
        if not cands:
            raise SystemExit("no reach map measured yet (run cram/working_height_sweep.sh)")
        dmin = min(c[0] for c in cands)
        same = [c for c in cands if c[0] == dmin]
        nmax = max(c[1] for c in same)
        good = [c for c in same if c[1] >= 0.8 * nmax]
        pick = max(good, key=lambda c: (inspectable_share(c[3]["torso"], top), c[1]))
        best = (dmin > 1e-6, -pick[1], pick[2], pick[3])
        self.lift_choice = {c[2]: dict(reach_from_above=c[1], inspectable=round(inspectable_share(c[3]["torso"], top), 3))
                            for c in same}
        self.exact, _, self.tag, d = not best[0], best[1], best[2], best[3]
        self.lift = d["torso"].upper()
        self.n_ok = -best[1]
        self.base_y = 2.2
        self.pts = [p for p in d["points"] if p["orient"] == "from above"]
        fl = DATA / f"garmi_reach_bws_left_{self.tag}.json"     # the left arm's own map, if measured
        self.pts_left = [p for p in json.loads(fl.read_text())["points"] if p["orient"] == "from above"] \
            if fl.is_file() else None
        cam = DATA / f"garmi_camera_pose_{self.tag}.json"
        c = json.loads((cam if cam.is_file() else DATA / "garmi_camera_pose.json").read_text())
        xyz = next(iter(c["cameras"].values()))["xyz"]
        self.camera = (xyz[0], xyz[1], xyz[2] - top)
        self.shoulders = c.get("shoulders")

    _full = None

    def status(self, hand, x, y):
        pts = self.pts
        if hand == "left":
            if self.pts_left:
                pts = self.pts_left
            else:                      # no left map: mirrored from the right arm (symmetric arms)
                y = 2 * self.base_y - y
        p = min(pts, key=lambda q: math.hypot(q["x"] - x, q["y"] - y))
        if math.hypot(p["x"] - x, p["y"] - y) > 0.075:
            # outside the sweep's work grid: the full-counter map of the same setting (0.90 m, MID), if it covers it
            if self.tag in ("top090_mid", "top090_mid_held") and hand != "left":
                if Reach._full is None:
                    f = DATA / "garmi_reach_bws.json"
                    Reach._full = [q for q in json.loads(f.read_text())["points"] if q["arm"] == "right"
                                   and q["orient"] == "from above"] if f.is_file() else []
                if Reach._full:
                    q = min(Reach._full, key=lambda q: math.hypot(q["x"] - x, q["y"] - y))
                    if math.hypot(q["x"] - x, q["y"] - y) <= 0.075:
                        return "reachable" if q["ok"] else "unreachable"
            return "unknown"
        return "reachable" if p["ok"] else "unreachable"


class Capability:
    """capability maps (cram/capability_maps.py) for one lift: reachability index per arm and task perceivability,
    in the world frame of the working stance; a step back by s m reads the maps at x + s"""
    _cache = {}

    def __new__(cls, lift, top):            # the maps are loaded once per (lift, counter height)
        key = (lift.lower(), round(top, 3))
        if key not in cls._cache:
            obj = super().__new__(cls)
            obj._ax = {}
            obj._init(lift, top)
            cls._cache[key] = obj
        return cls._cache[key]

    def __init__(self, lift, top):
        pass

    def _init(self, lift, top):
        C = DATA / "capability"
        self.lift, self.top = lift.lower(), top
        self.reach = {}
        for arm in ("right", "left"):
            f = C / f"reach_{arm}_{self.lift}.json"
            self.reach[arm] = self._index(json.loads(f.read_text())) if f.is_file() else None
        if self.reach["left"] is None and self.reach["right"] is not None:      # symmetric arms (MID: 0.44 / 0.44)
            self.reach["left"] = {(x, round(4.4 - y, 3), z): v for (x, y, z), v in self.reach["right"].items()}
            self.left_mirrored = True
        else:
            self.left_mirrored = False
        f = C / f"perceive_{self.lift}.json"
        self.per = self._index(json.loads(f.read_text()), key=None) if f.is_file() else None

    @staticmethod
    def _index(d, key="index"):
        return {(round(v["x"], 3), round(v["y"], 3), round(v["z"], 3)): (v[key] if key else v) for v in d["voxels"]}

    @staticmethod
    def _axes(m):
        return [sorted({k[i] for k in m}) for i in range(3)]

    def _near(self, m, x, y, z):
        """the voxel of the regular grid nearest to (x, y, z), None outside the map (bisect on the grid axes)"""
        if not m:
            return None
        ax = self._ax.get(id(m))
        if ax is None:
            ax = self._ax[id(m)] = self._axes(m)
        k = []
        for a, v in zip(ax, (x, y, z)):
            i = bisect.bisect_left(a, v)
            c = min((a[j] for j in (i - 1, i) if 0 <= j < len(a)), key=lambda q: abs(q - v))
            if abs(c - v) > 0.026:
                return None
            k.append(c)
        return m.get(tuple(k))

    def index(self, hand, x, y, h):
        return self._near(self.reach.get(hand), x, y, self.top + h)

    def perceive(self, task, x, y, h, max_step=0.15):
        """smallest step back (0, 0.05, ... max_step) after which the perception task can be done; None: not at all"""
        if not task:
            return 0.0
        for s in np.arange(0.0, max_step + 1e-9, 0.05):
            v = self._near(self.per, x + s, y, self.top + max(h, 0.02))
            if v and v.get(task):
                return round(float(s), 2)
        return None


def visible(cam, target_fp, target_top, others):
    tx, ty = target_fp[1], target_fp[2]
    for o_fp, o_top in others:
        for i in range(1, 40):
            s = i / 40
            x, y = cam[0] + s * (tx - cam[0]), cam[1] + s * (ty - cam[1])
            if inside(o_fp, x, y) and o_top > cam[2] + s * (target_top - cam[2]) + 0.005:
                return False
    return True


def generate(counter: Counter, design: str, tasks: list[str], step=0.025, promote=(), order_seed=None):
    req = MT.requirements(tasks)
    R = Reach(counter.top)
    CAP = Capability(R.lift, counter.top)
    placed, log = {}, {}
    cells = [(counter.front_x + 0.03 + i * step, counter.cy - counter.width / 2 + 0.03 + j * step)
             for i in range(int((counter.depth - 0.06) / step) + 1) for j in range(int((counter.width - 0.06) / step) + 1)]

    # 3. the board (P1, P11): both hands reach most of its cutting area
    bd, bw = req["board"] or (0.0, 0.0)
    if req["board"]:
        bd, bw = max(bd, 0.30), max(bw, 0.45)              # P11 minimum for a robot
        best = None
        for x, y in cells:
            fp = ("rect", x, y, (bd, bw))
            if not counter.contains(fp):
                continue
            samples = [(x + dx, y + dy) for dx in (-0.08, 0, 0.08) for dy in (-0.10, 0, 0.10)]
            sc = sum(R.status("right", *s) == "reachable" for s in samples) + \
                sum(R.status("left", *s) == "reachable" for s in samples)
            dex = sum((CAP.index("right", *s, 0.08) or 0) + (CAP.index("left", *s, 0.08) or 0) for s in samples) / 18
            sb = CAP.perceive(MT.PERCEIVE["board"], x, y, 0.06)
            if sb is None:                                  # the cutting area must be inspectable (P2)
                continue
            key = (sc, round(dex - W["step_back"] * sb, 3), -abs(y - R.base_y))
            if best is None or key > best[0]:
                best = (key, fp, dex, sb)
        placed["board"] = dict(fp=best[1], top=0.04, hand=None, role="WorkSurface", kind="CuttingBoard")
        log["board"] = dict(reason=f"both hands reach {best[0][0]} of 18 cutting-area samples (P1); mean reachability "
                                   f"index {best[2]:.2f}; inspectable after a step back of {best[3]:.2f} m (P2); size "
                                   f"{bw:.2f} x {bd:.2f} m across x deep (P11)")
    wx, wy = (placed["board"]["fp"][1], placed["board"]["fp"][2]) if "board" in placed else (counter.front_x + 0.2,
                                                                                            R.base_y)
    # the first task's ingredient starts on the board (it is worked there)
    on_board = MT.TASKS[tasks[0]].get("on_board")
    first = None if on_board is False else on_board[0] if on_board else next(
        (i for i in MT.TASKS[tasks[0]]["order"] if MT.CATALOGUE[i][1] == "Ingredient"), None)
    ox, oy = (on_board[1], on_board[2]) if on_board else (0.0, 0.0)
    # 4. the other items: holders (with their tools), containers / serving places, ingredients, supplies, stations
    todo = []
    for it in req["holders"]:
        todo.append((f"{it}_holder", it))
    in_kit = {m for ms in req.get("kits", {}).values() for m in ms}
    for it, hands in req["items"].items():
        if it in req["holders"] or it == first or it in in_kit:
            continue
        todo.append((it, None))
    stations = {k: v for k, v in ST.TEMPLATES["CT1_dual_arm_prep"]["overlays"].get(design, {}).items()
                if k != "probe" or "avocado_prep" in tasks}
    for s in stations:
        todo.append((f"station_{s}", None))
    prio = {"ToolHome": 0, "ServingPlace": 1, "Container": 1, "WastePlace": 2, "Ingredient": 3, "Supply": 3}   # within a class: most used first
    # tall, one-hand, immovable items first (stations right after the tool homes), flexible ones last
    todo.sort(key=lambda t: (prio.get(MT.CATALOGUE.get(t[0], (None, "Station"))[1], 5) if not t[0].startswith(
        "station") else 0.5, -req["uses"].get(t[1] or t[0], 0)))
    if order_seed is not None:        # search: a random placement order (stations keep going first)
        import random
        rng = random.Random(order_seed)
        st_, rest = [t for t in todo if t[0].startswith("station")], [t for t in todo if not t[0].startswith("station")]
        rng.shuffle(rest)
        todo = st_ + rest
    if promote:                       # repair: items that found no place in an earlier attempt go first (after stations)
        todo.sort(key=lambda t: 0 if t[0] in promote else 1)
    if first:
        k = MT.CATALOGUE[first]
        fx, fy = wx + ox, wy + oy
        placed[first] = dict(fp=(k[2][0], fx, fy, (k[2][1],)) if k[2][0] == "circle" else (k[2][0], fx, fy, k[2][1:]),
                             top=0.04 + k[3], hand="/".join(sorted(req["items"][first])), role=k[1], kind=k[0],
                             rests_on="board")
        log[first] = dict(reason=f"worked on the board ({tasks[0]})" + (f", offset ({ox:+.2f}, {oy:+.2f}) m from its "
                                                                       f"centre" if on_board else ""))
    for name, tool in todo:
        if name.startswith("station_"):
            kind, role, fp0, h, approach = f"{name[8:].capitalize()}Module", "ToolChangerStation", ("rect", 0.09, 0.09), \
                STATION_TOP, "from above"
            hands = {"left"} if name.endswith("finray") else {"right"}
            uses = 1
        else:
            kind, role, fp0, h, approach, _ = MT.CATALOGUE[name]
            hands = req["items"].get(tool or name, {"right"})
            uses = req["uses"].get(tool or name, 1)
        rej = dict(off_counter=0, gap=0, reach=0, reach_unknown=0, hidden=0, hides=0, side_blocked=0)
        cands = []
        for x, y in cells:
            fp = (fp0[0], x, y, (fp0[1],)) if fp0[0] == "circle" else (fp0[0], x, y, fp0[1:])
            if not counter.contains(fp):
                rej["off_counter"] += 1
                continue
            if approach == "from above" and h >= 0.05 and x - counter.front_x < MIN_PICK_DEPTH:
                rej["too_near_body"] = rej.get("too_near_body", 0) + 1     # tall items picked from above
                continue
            if any(gap(fp, p["fp"]) < GAP for n, p in placed.items() if p.get("rests_on") is None):
                rej["gap"] += 1
                continue
            either = "either" in hands
            need = ["left", "right"] if (either or "both" in hands) else sorted(hands)
            if either and role not in ("ToolChangerStation",):   # "either": only a hand that can grasp in this design
                need = [hd for hd in need if hd in GRASP_HANDS.get(design, ("left", "right"))]
            # natural full-body motion (user decision): the base may step sideways along the counter (<= MAX_BASE_SHIFT)
            # to reach an item; the maps move with the base, so the item is read at y - shift; the smallest shift wins
            shift_of, st, idx = {}, {}, {}
            for hd in need:
                best_ = None
                for sh in BASE_SHIFTS:
                    s_ = R.status(hd, x, y - sh)
                    i_ = CAP.index(hd, x, y - sh, h / 2)
                    # a base step counts only if it makes the item reachable; "unknown" is tolerated at the stance
                    good = (s_ == "reachable" or (sh == 0.0 and s_ == "unknown")) and not (
                        i_ is not None and i_ < MIN_INDEX)
                    if good and (best_ is None or (best_[0] == "unknown" and s_ == "reachable")):
                        best_ = (s_, i_, sh)
                        if s_ == "reachable":
                            break
                if best_ is None:
                    best_ = (R.status(hd, x, y), CAP.index(hd, x, y, h / 2), 0.0)
                st[hd], idx[hd], shift_of[hd] = best_
            ok_h = [hd for hd in need if st[hd] != "unreachable" and not (idx[hd] is not None and idx[hd] < MIN_INDEX)]
            if (either and not ok_h) or (not either and len(ok_h) < len(need)):
                rej["reach" if any(v == "unreachable" for v in st.values()) else "low_index"] = rej.get(
                    "reach" if any(v == "unreachable" for v in st.values()) else "low_index", 0) + 1
                continue
            use = min(ok_h, key=lambda hd: (abs(shift_of[hd]), -(idx[hd] or 0))) if either else None
            if either:
                st, idx = {use: st[use]}, {use: idx[use]}
            base_shift_signed = max((shift_of[hd] for hd in ([use] if either else need)), key=abs)
            base_shift = abs(base_shift_signed)
            unknown = "unknown" in st.values()
            idx = list(idx.values())
            sback = CAP.perceive(MT.PERCEIVE.get(name if not name.startswith("station") else None), x, y, h)
            if sback is None:
                rej["not_perceivable"] = rej.get("not_perceivable", 0) + 1
                continue
            others = [(p["fp"], p["top"]) for p in placed.values()]
            if not visible(R.camera, fp, h, others):
                rej["hidden"] += 1
                continue
            if any(not visible(R.camera, p["fp"], p["top"], [(fp, h)]) for p in placed.values()):
                rej["hides"] += 1
                continue
            if approach == "from the side":
                hd = use or sorted(hands)[0]
                sy = y - (fp0[1] + SIDE_CLEAR / 2) if hd == "right" else y + (fp0[1] + SIDE_CLEAR / 2)
                strip = ("rect", x, sy, (2 * fp0[1], SIDE_CLEAR))
                if any(gap(strip, p["fp"]) < 0 for p in placed.values()):
                    rej["side_blocked"] += 1
                    continue
            d = math.hypot(x - wx, y - wy)
            hs_ = [use] if either else sorted(hands)
            side = sum((y > wy + 0.05) if hd == "right" else (y < wy - 0.05) for hd in hs_) / len(hs_)
            tall = h * max(0.0, 0.6 - d) / 0.6
            obs = 0.0
            if approach == "from above":
                l = (x - R.camera[0], y - R.camera[1], h - R.camera[2])
                n = math.sqrt(sum(v * v for v in l))
                obs = abs(l[2]) / n                     # cos of the angle between the vertical approach and the sight line
            dex = min((i for i in idx if i is not None), default=0.5)
            score = (W["dist"] * d * uses + W["side"] * side + W["height"] * tall / 0.17 + W["observe"] * obs
                     + W["dexterity"] * (1 - dex) + W["step_back"] * sback + W["base_shift"] * base_shift * uses)
            cands.append((unknown, score, fp, dict(hand=use or "/".join(sorted(hands)), distance=round(d, 3), wrong_side=side, tall_near=round(tall, 3),
                                                   reach_index=round(dex, 2), step_back_to_perceive=sback,
                                                   base_shift_m=round(base_shift_signed, 2),
                                                   approach_along_sight=round(obs, 2))))
        if not cands:
            log[name] = dict(reason="NO admissible place", rejected=rej)
            continue
        cands.sort(key=lambda c: (c[0], c[1]))
        unknown, score, fp, terms = cands[0]
        placed[name] = dict(fp=fp, top=h, hand=terms["hand"], role=role, kind=kind)
        log[name] = dict(reason=f"best of {len(cands)} admissible places" + (" (reach UNKNOWN: no measured place fits)"
                         if unknown else ""), score=round(score, 3), terms=terms, rejected=rej)
        if name in req.get("kits", {}):                  # the kit's members wait on it, in a row, first used nearest
            members = req["kits"][name]
            widths = [2 * MT.CATALOGUE[m][2][1] if MT.CATALOGUE[m][2][0] == "circle" else MT.CATALOGUE[m][2][2]
                      for m in members]
            need = sum(widths) + GAP * (len(members) - 1)
            if need > fp[3][1] + 1e-9:
                log[name + "_kit_warning"] = dict(reason=f"kit needs {need:.2f} m, tray is {fp[3][1]:.2f} m wide: "
                                                         f"members closer than the planner margin")
            towards = -1 if fp[2] > wy else 1                  # +1: towards larger y
            edge = fp[2] - towards * need / 2                  # the member nearest the board first
            pos, cur = [], edge
            for w_ in widths:
                pos.append(cur + towards * w_ / 2)
                cur += towards * (w_ + GAP)
            for i, m in enumerate(members):
                km = MT.CATALOGUE[m]
                my = pos[i]
                placed[m] = dict(fp=(km[2][0], fp[1], my, (km[2][1],)) if km[2][0] == "circle" else
                                 (km[2][0], fp[1], my, km[2][1:]), top=h + km[3], hand=sorted(req["items"][m])[0],
                                 role=km[1], kind=km[0], rests_on=name)
                log[m] = dict(reason=f"on the {name} (P17 kit), position {i + 1} in the order of use")
        if tool:
            k = MT.CATALOGUE[tool]
            placed[tool] = dict(fp=(k[2][0], fp[1], fp[2], k[2][1:]), top=h + k[3], hand=sorted(req["items"][tool])[0],
                                role=k[1], kind=k[0], rests_on=name)
            log[tool] = dict(reason=f"on its holder {name} (P5)")
    # the strike spot (egg cracking): a flat place on the board on the side of the hand that holds the egg; the catch
    # cup moves to the other half (no crossing, P6). The egg hand is the carton's hand.
    if "crack_eggs" in tasks and "cup" in placed and "egg_carton" in placed and "board" in placed:
        egg_hand = placed["egg_carton"]["hand"]
        side = 1 if egg_hand == "left" else -1                 # +y is the robot's left
        k, cx, cy, p_ = placed["cup"]["fp"]
        placed["cup"]["fp"] = (k, cx, wy - side * 0.10, p_)
        placed["strike_spot"] = dict(fp=("rect", wx, wy + side * 0.10, (0.10, 0.10)), top=0.04, hand=egg_hand,
                                     role="WorkSurface", kind="StrikeSpot", rests_on="board")
        log["strike_spot"] = dict(reason=f"flat strike place on the board's {'left' if side > 0 else 'right'} half, "
                                         f"the egg hand ({egg_hand}) does not cross; the cup on the other half (P6)")
    return dict(counter=vars(counter), design=design, tasks=tasks, requirements={k: (sorted(v) if isinstance(v, set)
                else v) for k, v in req.items() if k != "items"} | {"items": {k: sorted(v) for k, v in req["items"].items()}},
                working_height=dict(counter_top=counter.top, lift=R.lift, lift_choice=R.lift_choice,
                                    capability_maps=dict(lift=CAP.lift, left_mirrored=CAP.left_mirrored,
                                                         perceivability=CAP.per is not None), reach_map=R.tag, reach_map_exact=R.exact,
                                    reach_points_from_above=R.n_ok, camera_above_counter=R.camera,
                                    shoulders=R.shoulders, left_arm="measured" if R.pts_left else
                                    "mirrored from the right arm (assumption)"),
                items={n: dict(kind=p["kind"], role=p["role"], hand=p["hand"], shape=p["fp"][0],
                               x=round(p["fp"][1], 3), y=round(p["fp"][2], 3), size=[round(v, 3) for v in p["fp"][3]],
                               top_m=round(p["top"], 3), rests_on=p.get("rests_on")) for n, p in placed.items()},
                explanation=log, weights=W)


def draw(L, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    c = L["counter"]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    P = lambda x, y: (-y, x)  # noqa: E731
    ax.add_patch(Rectangle(P(c["front_x"], c["cy"] + c["width"] / 2), c["width"], c["depth"], fc="#d9c7a6",
                           ec="#6b5a3e"))
    col = {"StrikeSpot": "#e0b070", "WorkSurface": "#c49a6c", "ToolHome": "#a07a4f", "Tool": "#555", "ServingPlace": "#f4f4f2",
           "Container": "#cfe0f3", "WastePlace": "#bbb", "Ingredient": "#9fc46a", "Supply": "#e6cf2e",
           "ToolChangerStation": "#6f6f78"}
    for n, it in sorted(L["items"].items(), key=lambda kv: kv[1]["top_m"]):
        x, y, s = it["x"], it["y"], it["size"]
        if it["shape"] == "circle":
            ax.add_patch(Circle(P(x, y), s[0], fc=col.get(it["role"], "w"), ec="k", lw=0.7))
        else:
            ax.add_patch(Rectangle(P(x - s[0] / 2, y + s[1] / 2), s[1], s[0], fc=col.get(it["kind"], col.get(
                it["role"], "w")), ec="k", lw=0.7, ls="--" if it["kind"] == "StrikeSpot" else "-"))
        if it.get("rests_on") and it["rests_on"] != "board":
            continue
        label = n.replace("_holder", " on holder").replace("station_", "station: ").replace("_", " ")
        ax.text(*P(x, y), label, ha="center", va="center", fontsize=6.5,
                color="w" if it["role"] in ("Tool", "ToolChangerStation", "ToolHome") else "k")
    ax.add_patch(Rectangle(P(c["front_x"] - 0.56, c["cy"] + 0.26), 0.52, 0.52, fc="#9aa3ad", ec="#333"))
    ax.text(*P(c["front_x"] - 0.30, c["cy"]), f"GARMI ({L['design']})\nlift {L['working_height']['lift']}",
            ha="center", va="center", fontsize=8)
    ax.set_xlim(-(c["cy"] + 0.75), -(c["cy"] - 0.75))
    ax.set_ylim(c["front_x"] - 0.6, c["front_x"] + c["depth"] + 0.05)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    wh = L["working_height"]
    ax.set_title(f"Generated layout: {', '.join(L['tasks'])}\ncounter {c['top']:.2f} m, reach map {wh['reach_map']}"
                 f"{'' if wh['reach_map_exact'] else ' (NOT this height)'}; left arm mirrored (DESIGN, stage 1)",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--design", default="hybrid", choices=["hybrid", "toolchanger", "hands"])
    a.add_argument("--tasks", default="avocado_prep")
    a.add_argument("--counter-top", type=float, default=0.90)
    a.add_argument("--name", default=None)
    a.add_argument("--search", type=int, default=0, help="random placement orders to try (0: deterministic only)")
    o = a.parse_args()
    tasks = o.tasks.split(",")
    def objective(L):
        """lower is better: 100 per item without a place, 1 per place of unknown reach, plus the heuristic scores"""
        E = L["explanation"].values()
        return (100 * sum(e["reason"].startswith("NO") for e in E) + sum("UNKNOWN" in e["reason"] for e in E)
                + sum(e.get("score", 0) for e in E))

    def run(seed=None):
        L, promote = generate(Counter(top=o.counter_top), o.design, tasks, order_seed=seed), []
        for attempt in range(3):      # repair by reordering
            failed = [n for n, e in L["explanation"].items() if e["reason"].startswith("NO")]
            if not failed:
                break
            promote = list(dict.fromkeys(promote + failed))
            L2 = generate(Counter(top=o.counter_top), o.design, tasks, promote=promote, order_seed=seed)
            if sum(e["reason"].startswith("NO") for e in L2["explanation"].values()) <= len(failed):
                L = L2
                L["repair"] = dict(promoted=promote, attempt=attempt + 1)
        return L

    L = run()
    base = objective(L)
    best_seed = None
    for seed in range(o.search):      # random-restart search over placement orders
        L2 = run(seed)
        if objective(L2) < objective(L) - 1e-9:
            L, best_seed = L2, seed
    L["search"] = dict(runs=1 + o.search, objective_deterministic=round(base, 3), objective=round(objective(L), 3),
                       best_seed=best_seed, method="random-restart over placement orders, greedy placement + repair")
    name = o.name or f"{o.design}_{'+'.join(tasks)}_top{int(round(o.counter_top * 100)):03d}"
    out = DATA / "scenes"
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(L, indent=1))
    draw(L, out / f"{name}.png")
    print(name, "| lift", L["working_height"]["lift"], "| map", L["working_height"]["reach_map"])
    for n, e in L["explanation"].items():
        print(f"  {n:16s} {e['reason']}  {e.get('terms', '')}")
