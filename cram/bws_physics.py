"""Physical consistency of the body-world system (BWS) of the avocado preparation: GARMI and the kitchen counter with
everything on it. Invariant, in EVERY simulated state of every scene: no body of the robot penetrates another body,
and no object penetrates another, except the contacts the task requires.

The monitor is a state-change callback of the world: the kinematic simulation updates the world's state in every
control cycle, and every ``every``-th update the monitor asks the world's collision detector (Bullet) for the closest
points of the checked pairs: robot body x object, object x object. Contacts deeper than the tolerance are classified:

  allowed (declared task contacts, with their own tolerance):
    held      a gripper / hand body with what it holds or is coupled to (attached tools and pieces)
    cutting   the knife with an avocado piece (cutting, quartering, slicing) or the butter (dipping)
    spreading the knife on a bread slice, up to SPREAD_TOL (the blade presses the crumb; deeper is cutting it)
    scooping  the spoon with an avocado piece (pitting, scraping, peeling)
    grasp     a gripper / hand body with an avocado piece, up to SQUEEZE_TOL (the fruit yields under the pads)
    fruit     two pieces of the same fruit along their cut faces, and the seed in its cavity
    resting   an object on the board or the counter, up to REST_TOL
  violation: every other contact deeper than TOL (the robot in the counter, a piece in the board, two tools ...)

Results per scene go into the scene record (scene.json 'physics'), with the step, the pair and the depth.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

TOL = 0.003               # m: deeper than this is a penetration (meshes, contact resolution)
REST_TOL = 0.004          # m: resting contact of an object on its support
SQUEEZE_TOL = 0.012       # m: pads pressing into the fruit while squeezing / holding (the indentation)
# per food: how far pads may press in before it is damage, not a grasp (egg shell: stiff; bread: soft crumb)
SQUEEZE_TOL_BY_FOOD = (("egg_", 0.001), ("bread_slice", 0.004))
SPREAD_TOL = 0.003        # m: a spreading blade on bread: the butter layer plus a light press into the crumb


def squeeze_tol(name: str) -> float:
    n = name.lower()
    return next((t for p, t in SQUEEZE_TOL_BY_FOOD if n.startswith(p)), SQUEEZE_TOL)

ROBOT_GRIP = ("finger", "hand", "gripper", "tool_plate", "finray", "probe", "_tcp", "palm", "thumb", "index", "middle",
              "ring", "pinky", "link8", "flange")
SUPPORTS = ("counter", "countertop", "cutting_board", "board", "rack", "table", "map", "holder")


def _name(b) -> str:
    return str(b.name.name if hasattr(b.name, "name") else b.name)


def is_food(name: str) -> bool:
    """a food piece the hands and tools may touch: avocado pieces, eggs (egg_<n>, not the carton), bread slices"""
    import re
    n = name.lower()
    return n.startswith("avocado") or n.startswith("bread_slice") or n.startswith("butter_block") \
        or re.match(r"egg_\d", n) is not None


def _kind(name: str) -> str:
    n = name.lower()
    if is_food(n):
        return "fruit"
    if "knife" in n:
        return "knife"
    if "spoon" in n:
        return "spoon"
    if any(s in n for s in SUPPORTS):
        return "support"
    return "object"


def _monitor_class():
    from semantic_digital_twin.callbacks.callback import StateChangeCallback

    @dataclass(eq=False)
    class PenetrationMonitor(StateChangeCallback):
        k: object = None
        every: int = 4
        n: int = field(default=0, init=False)
        log: list = field(default_factory=list, init=False)
        step: str = field(default="", init=False)
        _pairs: object = field(default=None, init=False)
        _version: object = field(default=None, init=False)

        def on_state_change(self, **kwargs):
            self.n += 1
            if self.n % self.every == 0:
                try:
                    self.check()
                except Exception as e:  # noqa: BLE001 - a failed check is recorded, never stops the robot
                    self.log.append(dict(t=time.time(), step=self.step, error=f"{type(e).__name__}: {str(e)[:120]}"))

        def _matrix(self):
            """robot body x object and object x object pairs with collision geometry (rebuilt when bodies change)"""
            from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix
            w = self._world
            ver = len(w.bodies)
            if self._pairs is not None and ver == self._version:
                return self._pairs
            robot = {id(b) for b in self.k.pr2.bodies}
            coll = [b for b in w.bodies if b.has_collision()]
            rb = [b for b in coll if id(b) in robot]
            ob = [b for b in coll if id(b) not in robot]
            checks = set()
            for a in rb:
                for b in ob:
                    checks.add(CollisionCheck.create_and_validate(a, b, 0.0))
            for i, a in enumerate(ob):
                for b in ob[i + 1:]:
                    if _kind(_name(a)) == "support" and _kind(_name(b)) == "support":
                        continue
                    checks.add(CollisionCheck.create_and_validate(a, b, 0.0))
            self._pairs, self._version = CollisionMatrix(checks), ver
            self._robot = robot
            return self._pairs

        def classify(self, a, b, depth):
            na, nb = _name(a), _name(b)
            ra, rb = id(a) in self._robot, id(b) in self._robot
            ka, kb = _kind(na), _kind(nb)
            held = {id(x) for x in getattr(self.k, "_held_bodies", lambda: [])()}
            if ra or rb:
                r_name, o, ko = (na, b, kb) if ra else (nb, a, ka)
                grip = any(g in r_name.lower() for g in ROBOT_GRIP)
                if id(o) in held and grip:
                    return "held"
                if ko == "fruit" and grip and depth <= squeeze_tol(_name(o)):
                    return "grasp"
                if ko in ("knife", "spoon") and grip:
                    return "held"
                return None
            kinds = {ka, kb}
            if kinds == {"fruit"}:
                return "fruit"
            if kinds == {"fruit", "knife"}:
                if "bread_slice" in na + nb:          # spreading: the blade presses the crumb, it must not cut it
                    return "spreading" if depth <= SPREAD_TOL else None
                return "cutting"
            if kinds == {"fruit", "spoon"}:
                return "scooping"
            if "support" in kinds and depth <= REST_TOL:
                return "resting"
            return None

        def check(self):
            det = self._world.collision_manager.collision_detector
            res = det.check_collisions(self._matrix())
            for c in res.contacts:
                d = -float(c.distance)
                if d <= TOL:
                    continue
                kind = self.classify(c.body_a, c.body_b, d)
                self.log.append(dict(t=time.time(), step=self.step, a=_name(c.body_a), b=_name(c.body_b),
                                     depth_mm=round(1e3 * d, 1), allowed=kind))

        def summary(self, t0=None, t1=None) -> dict:
            rows = [r for r in self.log if "error" not in r and (t0 is None or t0 <= r["t"] <= (t1 or 1e18))]
            bad = [r for r in rows if not r["allowed"]]
            worst = {}
            for r in bad:
                key = (r["a"], r["b"], r["step"])
                if key not in worst or r["depth_mm"] > worst[key]["depth_mm"]:
                    worst[key] = r
            allowed = {}
            for r in rows:
                if r["allowed"]:
                    allowed[r["allowed"]] = max(allowed.get(r["allowed"], 0.0), r["depth_mm"])
            return dict(states_checked=self.n // self.every, violations=len(bad),
                        worst=sorted(worst.values(), key=lambda r: -r["depth_mm"])[:12],
                        allowed_max_mm=allowed,
                        errors=sum("error" in r for r in self.log if t0 is None or t0 <= r["t"] <= (t1 or 1e18)))

    return PenetrationMonitor


def attach(k, every=4):
    """Register the monitor on the kitchen's world (once)."""
    if getattr(k, "physics", None) is not None:
        return k.physics
    M = _monitor_class()
    k.physics = M(_world=k.world, k=k, every=every)
    return k.physics


def allow_structural_self_overlaps(k) -> list[str]:
    """Self-pairs of the robot that already interpenetrate in its parked rest state and that its SRDF does not
    disable (GARMI: the telescoping lift's links, the body around the lift) are structural overlaps of the collision
    meshes, not collisions: allow them, so collision-avoiding motions can start. Returns the pairs (logged)."""
    from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix
    from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionBetweenGroups
    w = k.world
    rb = [b for b in k.pr2.bodies if b.has_collision()]
    adj = {frozenset((id(b), id(b.parent_connection.parent))) for b in rb if b.parent_connection is not None}
    checks = {CollisionCheck.create_and_validate(a, b, 0.0) for i, a in enumerate(rb) for b in rb[i + 1:]
              if frozenset((id(a), id(b))) not in adj}
    res = w.collision_manager.collision_detector.check_collisions(CollisionMatrix(checks))
    matrix = w.collision_manager
    out = []
    for c in res.contacts:
        if c.distance >= 0:
            continue
        pair = CollisionCheck.create_and_validate(c.body_a, c.body_b)
        ignored = any(pair in getattr(r, "allowed_collision_pairs", set()) for r in matrix.ignore_collision_rules) \
            if hasattr(matrix, "ignore_collision_rules") else False
        if ignored:
            continue
        with w.modify_world():
            w.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(body_group_a=[c.body_a], body_group_b=[c.body_b]))
        out.append(f"{_name(c.body_a)}/{_name(c.body_b)} {1e3 * c.distance:.0f} mm")
    return out


def allow_task_contacts(k):
    """The contacts the preparation requires, declared to Giskard's collision avoidance (recomputed at every matrix
    update, because the avocado's pieces change): a tool (knife, spoon, probe, gripper module, Fin Ray) with an avocado
    piece, a gripper / hand body with an avocado piece, a gripper / hand body with a tool. Everything else stays
    avoided (the counter, the board, the rack, other objects, the robot itself)."""
    from dataclasses import dataclass as _dc
    from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
    from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionRule

    robot = {id(b) for b in k.pr2.bodies}

    @_dc(eq=False)
    class AllowTaskContacts(AllowCollisionRule):
        def _update(self, world):
            bodies = [b for b in world.bodies if b.has_collision()]
            fruit = [b for b in bodies if is_food(_name(b))]
            tools = [b for b in bodies if id(b) not in robot and "rack" not in _name(b).lower() and "holder" not in _name(b).lower() and any(
                t in _name(b).lower() for t in ("knife", "spoon", "tool_", "probe"))]
            grip = [b for b in bodies if id(b) in robot and any(g in _name(b).lower() for g in ROBOT_GRIP)]
            pairs = set()
            # the tools may touch only the food the current step works on, when the scenario names it (k.tool_food:
            # a callable returning names, e.g. the butter and the slice being spread, not the slices in the rack)
            tf = getattr(k, "tool_food", None)
            names = tf() if callable(tf) else None
            tool_fruit = fruit if names is None else [f for f in fruit if _name(f) in names]
            for a in grip:
                for f in fruit:
                    pairs.add(CollisionCheck.create_and_validate(a, f))
            for a in tools:
                for f in tool_fruit:
                    pairs.add(CollisionCheck.create_and_validate(a, f))
            for g in grip:
                for t in tools:
                    pairs.add(CollisionCheck.create_and_validate(g, t))
            # a tool sits in its rack slot, a piece rests on the board: resting contacts (the monitor still checks depth)
            rack = [b for b in bodies if "rack" in _name(b).lower()]
            surfaces = [b for b in bodies if _name(b) in ("countertop", "cutting_board") or "holder" in _name(b)]
            for t in tools:
                for r in rack:
                    pairs.add(CollisionCheck.create_and_validate(t, r))
            for f in fruit + tools:                        # pieces on the board, a tool put down on the counter
                for sf in surfaces:
                    pairs.add(CollisionCheck.create_and_validate(f, sf))
            # a tool or piece coupled to / held by an arm belongs to it (attached object): every robot body may be
            # near it (its distance to the own forearm is constant and lies inside the default buffer)
            rb = [b for b in bodies if id(b) in robot]
            for t in tools + fruit:
                if self._on_robot(t):
                    for r in rb:
                        pairs.add(CollisionCheck.create_and_validate(r, t))
            self.allowed_collision_pairs = pairs

        @staticmethod
        def _on_robot(b, depth=6):
            p = b.parent_connection
            while p is not None and depth > 0:
                if id(p.parent) in robot:
                    return True
                p, depth = p.parent.parent_connection, depth - 1
            return False

    with k.world.modify_world():
        k.world.collision_manager.add_ignore_collision_rule(AllowTaskContacts())


WORK_SURFACE_BUFFER = 0.015   # m: the robot's margin to the worktop, cabinet and board (CRAM's GARMI default: 0.05 m
                              # to everything, which keeps the forearm too high to press a probe onto a fruit on the
                              # board); penetration (distance < 0) stays a violation


def work_surface_margin(k):
    from semantic_digital_twin.collision_checking.collision_rules import AvoidCollisionBetweenGroups
    w = k.world
    surfaces = [b for b in w.bodies if b.has_collision() and (_name(b) in ("countertop", "counter_cabinet",
                                                                           "cutting_board", "board") or "holder" in _name(b))]
    # containers a tool works in or next to (the butter dish, the bread rack): a tool's margin, not CRAM's 5 cm
    containers = [b for b in w.bodies if b.has_collision() and any(c in _name(b).lower() for c in ("dish", "bread_rack"))]
    robot = [b for b in k.pr2.bodies if b.has_collision()]
    tools = [b for b in w.bodies if b.has_collision() and b not in robot and "rack" not in _name(b).lower() and "holder" not in _name(b).lower() and any(
        t in _name(b).lower() for t in ("knife", "spoon", "tool_", "probe"))]
    with w.modify_world():
        w.collision_manager.add_default_rule(AvoidCollisionBetweenGroups(
            body_group_a=robot, body_group_b=surfaces, buffer_zone_distance=WORK_SURFACE_BUFFER,
            violated_distance=0.0))
        # the arm folds tightly to take a tool from the rack: CRAM's GARMI self-collision buffer (0.03 m) and the
        # external buffer to a coupled tool (0.05 m, its constant distance to the own forearm is 0.049 m) stall it;
        # margins of 10 mm (self) and 5 mm (tools), penetration still a violation
        w.collision_manager.add_default_rule(AvoidCollisionBetweenGroups(
            body_group_a=robot, body_group_b=robot, buffer_zone_distance=SELF_BUFFER, violated_distance=0.0))
        w.collision_manager.add_default_rule(AvoidCollisionBetweenGroups(
            body_group_a=robot, body_group_b=tools, buffer_zone_distance=TOOL_BUFFER, violated_distance=0.0))
        # a held tool works close to the board (the knife's plane runs ~3 cm above it): 5 mm margin
        w.collision_manager.add_default_rule(AvoidCollisionBetweenGroups(
            body_group_a=tools, body_group_b=surfaces + containers, buffer_zone_distance=TOOL_BUFFER,
            violated_distance=0.0))
        # a tool near food it does not (yet) work on (a knife passing over the slice it will spread): avoided with
        # the tool margin; touching is allowed only by the task contacts (allow_task_contacts, k.tool_food)
        foods = [b for b in w.bodies if b.has_collision() and is_food(_name(b))]
        if foods and tools:
            w.collision_manager.add_default_rule(AvoidCollisionBetweenGroups(
                body_group_a=tools, body_group_b=foods, buffer_zone_distance=TOOL_BUFFER, violated_distance=0.0))
    return [_name(b) for b in surfaces]


SELF_BUFFER, TOOL_BUFFER = 0.010, 0.005
