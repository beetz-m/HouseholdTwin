"""
CRAMERA lab "Preparing an avocado": the avocado kitchen (cram/avocado_kitchen.py) served live to the CRAMERA viewer of
the assistance labs' stack (cramera 709833c + CRAM e363f8df70, ~/.virtualenvs/cramera-assist), with its commands,
questions and views on the viewer's question panel, and every PR2 motion published and recorded.

The operator (a visitor of the lab) clicks or types:
  - commands: detect, squeeze, wait two days, cut round the seed, twist the halves apart, spoon out the seed, reset,
    and the agent's missions (guacamole now / half now, half tomorrow / guacamole in two days);
  - questions: what is it, how ripe, where is the seed, should I squeeze first, guacamole now or store it, ...;
  - views: the robot's belief, what it imagined, how the execution went, the plans compared, the effect audit.
A command is checked against the state, queued and executed by a worker thread; the 3D view follows the PR2. The run is
recorded; saving it from the viewer (or stopping the lab) writes a CRAMERA recording.

    cram/avocado_lab.sh                      # viewer :8714 + live :8772, opens nothing (prints the URL)
    cram/avocado_lab.sh --do detect,squeeze,cut,twist,spoon   # scripted run, then saved as a recording and exit

Forces, torques and outcomes come from the avocado mechanics on the hidden true avocado (food/avocado_process.py);
the kinematic simulation lets knife, fingers and spoon pass through the fruit (no contact physics).
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import avocado_kitchen as K  # noqa: E402
import avocado_agent as AG  # noqa: E402
import avocado_sdt as SDT  # noqa: E402
from avocado_pr2_demo import Live  # noqa: E402
from avocado_world import Avocado  # noqa: E402
from plan_running import perform_steps  # noqa: E402

from cramera_bridge.questions.knowledge import QueryDomain  # noqa: E402
from cramera_bridge.questions.presets import Preset  # noqa: E402
from cramera_bridge.visualization import LiveVisualization  # noqa: E402
from cramera_protocol.questions import QueryScope  # noqa: E402

LIVE_PORT = int(os.environ.get("AVOCADO_LIVE_PORT", "8772"))

# Compatibility of the pinned pair: cramera 709833c's perception images read camera.root_T_forward_view, which CRAM
# e363f8df70 names world_T_forward_view (the same world-space pose: root.global_transform @ optical_R_forward_view).
from semantic_digital_twin.robots.robot_parts import Camera  # noqa: E402
if not hasattr(Camera, "root_T_forward_view"):
    Camera.root_T_forward_view = property(lambda self: self.world_T_forward_view)


def kitchen_domains(k):
    node = (lambda: k.node)
    domains = [QueryDomain(f"cmd_{n}", K.Command, [c]) for n, c in k.commands.items()]
    domains += [QueryDomain("command", K.Command, Live(lambda: list(k.commands.values()))),
                QueryDomain("command_log", K.CommandRecord, Live(lambda: k.log[::-1])),
                QueryDomain("avocado", Avocado, Live(lambda: k.world.get_semantic_annotations_by_type(Avocado))),
                QueryDomain("belief_variable", SDT.BeliefVariable, Live(lambda: node().variables if node() else [])),
                QueryDomain("answer", SDT.CompetenceAnswer, Live(lambda: node().answers[::-1] if node() else [])),
                QueryDomain("imagined", SDT.ImaginedOutcome, Live(lambda: node().imagined if node() else [])),
                QueryDomain("monitoring", SDT.MonitoringRecord, Live(lambda: node().monitoring if node() else [])),
                QueryDomain("plan_option", AG.OptionResult, Live(lambda: k.agent.results if k.agent else [])),
                QueryDomain("decision", AG.Decision, Live(lambda: k.agent.decisions if k.agent else [])),
                QueryDomain("effect_audit", AG.EffectAudit, Live(lambda: k.agent.audits if k.agent else []))]
    return domains


def kitchen_presets(k):
    def code(n):
        return f"an(entity(cmd_{n}).where(cmd_{n}.issued == True))"
    listed = [Preset(c.label, code(n), requires_live=True) for n, c in k.commands.items()]
    listed += [Preset(t, c, requires_live=True) for t, c in (
        ("Show what I can ask or command", "an(entity(command))"),
        ("Show the robot's answers", "an(entity(answer))"),
        ("Show the robot's belief about the avocado", "an(entity(belief_variable))"),
        ("Show what the robot imagined", "an(entity(imagined))"),
        ("Show how the execution went", "an(entity(monitoring))"),
        ("Show the command log", "an(entity(command_log))"),
        ("Show the plans the agent compared", "an(entity(plan_option))"),
        ("Show the agent's decision", "an(entity(decision))"),
        ("Show which goals were achieved and which risks prevented", "an(entity(effect_audit))"))]
    unlisted = [Preset(t, code(n), requires_live=True) for n, ts in K.SAYINGS.items() for t in ts]
    return listed, unlisted


def serve_lab(k, viz):
    """Put the kitchen on the viewer's question panel; the world's own questions stay below the kitchen's."""
    pub = viz.publisher
    knowledge = pub.require_desk().knowledge_of(QueryScope.CURRENT_STATE)
    knowledge.domains.extend(kitchen_domains(k))
    knowledge.extra_names.update(kitchen=k)
    listed, unlisted = kitchen_presets(k)
    pub.require_desk().unlisted_presets.extend(unlisted)
    world_change = pub.observe_model_change

    def observe_model_change():            # the publisher rebuilds the world's presets on every model change
        world_change()
        desk = pub.require_desk()
        desk.presets = listed + [p for p in desk.presets if p not in listed]
    pub.observe_model_change = observe_model_change
    observe_model_change()


CAMERA = {"position": [1.15, 1.35, 1.75], "target": [2.4, 2.2, 0.9], "fov": 50.0, "far": 60.0}
ENVIRONMENT = "Avocado kitchen (iai apartment)"
if K.GARMI:      # GARMI at the countertop: seen across the counter, facing the robot (from behind, its head hid the board)
    CAMERA = {"position": [3.25, 3.05, 1.75], "target": [2.15, 2.10, 1.00], "fov": 50.0, "far": 30.0}
    ENVIRONMENT = "Single countertop (EASE apartment materials)"
ROBOT_LABEL = {"pr2": "PR2", "hybrid": "GARMI (soft gripper + tool changer)", "toolchanger": "GARMI (two tool changers)",
               "hands": "GARMI (two dexterous hands)"}[K.ROBOT]
HIDDEN = [0.0, 0.0, -50.0, 0.0, 0.0, 0.0, 1.0]       # where a piece waits in the replay while it does not exist


class RemovedPieces:
    """Keep what a recording needs of the avocado pieces the kitchen takes out of the world.

    CRAMERA writes a recording's objects from the world as it is at the end, so the whole fruit, the halves before
    pitting and the seed (replaced or removed during the run) would be missing from the replay, and pieces that
    appear later would stand at their first pose from frame 0. Each removed piece's part bodies are described (mesh
    files included) just before removal; after the recording is written they are added to its scene, and every
    object is parked out of sight in the frames where it did not exist."""

    def __init__(self, k, pub):
        import tempfile
        self.k, self.pub = k, pub
        self.staging = Path(tempfile.mkdtemp(prefix="avocado_lab_pieces_"))
        self.described = {}
        drop = k.drop_piece

        def drop_piece(tag):
            self.describe(tag)
            drop(tag)
        k.drop_piece = drop_piece
        finish = pub.finish_recording

        def finish_recording():
            status = finish()
            self.complete(pub.locations.local_scenes / "__recording__")
            return status
        pub.finish_recording = finish_recording

    def describe(self, tag):
        from cramera_bridge.export.world_models import ObjectFiles
        from cramera_bridge.geometry import NumericPose
        from cramera_bridge.live.world_model import ObjectKey
        files = ObjectFiles(self.staging)
        for body in self.k.world.bodies:
            if str(body.name).startswith(f"{tag}_"):
                key = ObjectKey.of(body)
                d = files.describe(body, key, NumericPose.of_entity(self.k.world, body).published())
                self.described[key] = d.to_json()

    def complete(self, bundle):
        if not (bundle / "scene.json").is_file():
            return
        scene = json.loads((bundle / "scene.json").read_text())
        traj = json.loads((bundle / "trajectory.json").read_text())
        have = {o["key"] for o in scene["objects"]}
        added = [d for key, d in self.described.items() if key not in have]
        if added:
            shutil.copytree(self.staging, bundle, dirs_exist_ok=True)
            scene["objects"] += added
        for o in scene["objects"]:              # absent in a frame = not in the world then
            first = next((f[o["key"]] for f in traj["objects"] if o["key"] in f), None)
            if first is not None:
                o["spawn"] = first if o["key"] in traj["objects"][0] else HIDDEN
            for f in traj["objects"]:
                f.setdefault(o["key"], HIDDEN)
        scene["camera"] = dict(CAMERA)             # the counter seen over the PR2's left shoulder
        scene["task"] = scene.get("task") or f"{ROBOT_LABEL} prepares an avocado: detect, squeeze, cut round the seed, twist, spoon"
        scene["environmentName"] = scene.get("environmentName") or ENVIRONMENT
        scene["robotVariant"] = K.ROBOT
        for key, attr in (("labSteps", "lab_steps"), ("toolExchanges", "exchanges"), ("baseMoves", "base_moves"), ("endEffectorTerms", "ee_terms"), ("vignette", "vignette")):
            scene[key] = getattr(self.k, attr, [])
        at = traj.get("at") or []
        for row in scene.get("vignette") or []:          # each scene's frames, for the Vignette pane and task cards
            row["f0"] = next((i for i, t in enumerate(at) if t >= row["t0"]), max(len(at) - 1, 0))
            row["f1"] = max((i for i, t in enumerate(at) if t <= row.get("t1", row["t0"])), default=row["f0"])
            row["frames"] = len(at)
        log = getattr(getattr(self.k, "truth", None), "log", None)   # the executed outcomes on the true fruit, with
        if log is not None:                                          # the model and version that computed each
            scene["processOutcomes"] = log.to_json()
        if getattr(self.k, "physics", None) is not None:   # the BWS physics over the whole recording
            scene["physics"] = self.k.physics.summary()
        if scene.get("vignette"):                         # the route decision of the scenario (KB: RouteDecision)
            scene["vignetteRoute"] = dict(chosen=getattr(self.k, "route_taken", None),
                                          reason=getattr(self.k, "route_reason", None),
                                          probs=getattr(self.k, "route_probs", None),
                                          limits=getattr(self.k, "decision_limits", None),
                                          applied=getattr(self.k, "applied_commitment", None))
            from vignette_bench import vignette_fruit_record   # the hidden truth, as the benchmark keeps it per fruit
            scene["fruitRecord"] = vignette_fruit_record(self.k)
        (bundle / "scene.json").write_text(json.dumps(scene, default=str))
        (bundle / "trajectory.json").write_text(json.dumps(traj))
        K.say(f"recording completed: {len(added)} removed pieces added, {len(scene['objects'])} objects")


def save_recording(name):
    """Copy the written __recording__ bundle to scenes/<name> (the viewer's scene picker lists it)."""
    scenes = Path(os.environ["CRAMERA_DATA"]) / "scenes"
    named = scenes / name
    shutil.rmtree(named, ignore_errors=True)
    shutil.copytree(scenes / "__recording__", named)
    doc = json.loads((named / "scene.json").read_text())
    doc["name"] = name
    (named / "scene.json").write_text(json.dumps(doc))
    return named


# %% the lab's control page
PANEL_PORT = int(os.environ.get("AVOCADO_PANEL_PORT", "8773"))
VIEWER_PORT = int(os.environ.get("AVOCADO_VIEWER_PORT", "8714"))


def _rows(items, limit=40):
    out = []
    for x in list(items)[:limit]:
        d = vars(x) if hasattr(x, "__dict__") else {"value": x}
        out.append({k: (v if isinstance(v, (int, float, bool)) or v is None else str(v)[:400])
                    for k, v in d.items() if not k.startswith("_") and k not in ("KITCHEN",)})
    return out


class ControlPage:
    """The lab's own page: the CRAMERA 3D view (live) beside the kitchen's commands, questions and views.

    The CRAMERA question panel of the pinned viewer lists only questions about saved scenes (it drops presets that
    need a live run and answers from the bundle), so the operator's controls are served here by the lab process."""

    def __init__(self, k, viz):
        self.k, self.viz, self.saved = k, viz, []

    def state(self):
        k = self.k
        node = k.node
        return {
            "commands": [dict(name=n, label=c.label, kind=c.kind, help=c.help, available=c.available, status=c.status)
                         for n, c in k.commands.items()],
            "busy": k.busy, "queued": k.queue.qsize(),
            "log": _rows(k.log[::-1], 30),
            "answers": _rows(node.answers[::-1] if node else [], 12),
            "belief": _rows(node.variables if node else [], 30),
            "monitoring": _rows(node.monitoring if node else [], 30),
            "imagined": _rows(node.imagined[-12:] if node else [], 12),
            "decisions": _rows(k.agent.decisions if k.agent else []),
            "options": _rows(k.agent.results if k.agent else [], 20),
            "audit": _rows(k.agent.audits if k.agent else [], 30),
            "saved": self.saved,
            "viewer": f"http://127.0.0.1:{VIEWER_PORT}/?layout=scene&live=http://127.0.0.1:{LIVE_PORT}",
        }

    def match(self, text):
        t = " ".join(text.lower().replace("?", " ").split())
        for n, c in self.k.commands.items():
            if t == c.label.lower().rstrip("?").strip():
                return n
        for n, phrases in K.SAYINGS.items():
            if any(t == p.lower().rstrip("?").strip() or p.lower().rstrip("?").strip() in t for p in phrases):
                return n
        return None

    def save(self):
        pub = self.viz.publisher
        pub.finish_recording()                       # completed by RemovedPieces
        name = time.strftime("avocado_lab_%Y%m%d_%H%M%S")
        save_recording(name)
        pub.recording.discard()
        pub.recording.start()
        self.saved.append(name)
        return f"saved as {name}: open http://127.0.0.1:{VIEWER_PORT}/?scene={name}"

    def serve_forever(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        page = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self.reply(200, PANEL_HTML, "text/html; charset=utf-8")
                elif self.path == "/api/state":
                    self.reply(200, json.dumps(page.state()))
                elif self.path == "/api/structure":       # intention, realization, causal (avocado_structure.py)
                    import avocado_structure
                    try:
                        self.reply(200, json.dumps(avocado_structure.structure(page.k), default=str))
                    except Exception as e:  # noqa: BLE001 - reported to the panes
                        self.reply(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))
                elif self.path == "/api/aicor":           # the AICOR account with the live episode (avocado_aicor.py)
                    import avocado_aicor
                    try:
                        self.reply(200, json.dumps(avocado_aicor.account(page.k), default=str))
                    except Exception as e:  # noqa: BLE001 - reported to the pane
                        self.reply(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))
                elif self.path == "/api/sdt":             # the SDT view: node, belief, truth, laws, release (avocado_sdt_view.py)
                    import avocado_sdt_view
                    try:
                        self.reply(200, json.dumps(avocado_sdt_view.snapshot(page.k), default=str))
                    except Exception as e:  # noqa: BLE001 - reported to the pane
                        self.reply(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))
                elif self.path == "/api/theory":          # the axioms and their live audit (avocado_theory_live.py)
                    try:
                        self.reply(200, json.dumps(page.k.theory.theory(), default=str))
                    except Exception as e:  # noqa: BLE001 - reported to the pane
                        self.reply(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))
                else:
                    self.reply(404, json.dumps({"error": "not found"}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                try:
                    if self.path == "/api/do":
                        name = body.get("name") or page.match(body.get("text", ""))
                        if name not in page.k.commands:
                            return self.reply(200, json.dumps({"ok": False, "message": "I did not understand that"}))
                        page.k._last.pop(name, None)
                        page.k.request(page.k.commands[name])
                        return self.reply(200, json.dumps({"ok": True, "name": name}))
                    if self.path == "/api/sdt/whatif":      # recompute the laws with moved constants (kitchen untouched)
                        import avocado_sdt_view
                        return self.reply(200, json.dumps(avocado_sdt_view.whatif(page.k, body), default=str))
                    if self.path == "/api/save":
                        return self.reply(200, json.dumps({"ok": True, "message": page.save()}))
                except Exception as e:                  # an interactive page reports and goes on
                    return self.reply(200, json.dumps({"ok": False, "message": f"{type(e).__name__}: {e}"}))
                self.reply(404, json.dumps({"error": "not found"}))

        server = ThreadingHTTPServer(("127.0.0.1", PANEL_PORT), Handler)
        K.say(f"avocado lab: open http://127.0.0.1:{PANEL_PORT}/")
        server.serve_forever()


PANEL_HTML = (Path(HERE) / "avocado_lab.html").read_text() if (Path(HERE) / "avocado_lab.html").is_file() else ""


# the BWS invariant: the robot avoids its surroundings and itself while it moves (Giskard collision avoidance);
# AVOCADO_COLLISION_AVOIDANCE=0 switches it off (the former kinematic runs)
COLLISION_AVOIDANCE = os.environ.get("AVOCADO_COLLISION_AVOIDANCE", "1") == "1"
ARM_BASE_LOCK = os.environ.get("GARMI_ARM_BASE_LOCK", "1") == "1"
FULL_BODY_STEPS = {"NavigateAction", "LookAtAction", "ParkArmsAction", "MoveTorsoAction", "DetectAction"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--do", default="", help="comma-separated commands to run, then save the recording and exit")
    ap.add_argument("--name", default="avocado_lab_run", help="name of the saved recording (with --do)")
    args, _ = ap.parse_known_args()
    k = K.AvocadoKitchen()
    import avocado_theory_live              # the axioms audited live on every executed step (Theory tab)
    k.theory = avocado_theory_live.TheoryAudit(k)
    import appearance                       # realistic materials and lighting in CRAMERA (AVOCADO_APPEARANCE=plain: off)
    dressed = appearance.dress_kitchen(k.world, robot_bodies=k.pr2.bodies)
    tools = appearance.dress_tools(k.world)
    appearance.stage_bundles()
    K.say(f"appearance: {dressed}, {tools} tools textured")
    viz = LiveVisualization(world=k.world, port=LIVE_PORT, read_ros_markers=False, read_robokudo_images=False).start()
    if K.GARMI:     # GARMI: each action as its own plan (a combined plan stalls GARMI's arm goals; found 2026-11-28)
        def _perform(steps):
            for i, st in enumerate(steps):
                try:
                    k._step_start_base = k.pr2.root.global_pose.to_np()[:3, 3].round(3).tolist()
                    # arm motions with the base locked, as the reach maps were measured (garmi_reach.py): with
                    # full-body control the holding hand's approach drove the base 0.5 m sideways, whatever the
                    # base's cost, and the knife then could not go round the seed (2026-12-07); drives and the look
                    # keep the full body
                    mb = getattr(k.pr2, "mobile_base", None)
                    lock = ARM_BASE_LOCK and mb is not None and type(st).__name__ not in FULL_BODY_STEPS
                    prev = getattr(mb, "full_body_controlled", None)
                    if lock:
                        mb.full_body_controlled = False
                    try:
                        perform_steps(k.world, k.pr2, [st], extensions=[viz.progress()],
                                      collision_avoidance=COLLISION_AVOIDANCE, natural_base=True)
                    finally:
                        if lock:
                            mb.full_body_controlled = prev
                    if os.environ.get("GARMI_TRACE_BASE"):
                        b1 = k.pr2.root.global_pose.to_np()[:3, 3].round(3).tolist()
                        K.say(f"   step {i + 1}/{len(steps)} {type(st).__name__}: base {k._step_start_base} -> {b1}")
                except Exception as e:                    # name the failed step (diagnosis of motion failures)
                    tgt = getattr(st, "target_pose", None) or getattr(st, "target_location", None)
                    K.say(f"STEP FAILED {i + 1}/{len(steps)}: {type(st).__name__} "
                          f"{getattr(getattr(st, 'arm', None), 'name', '')} target {tgt}: {type(e).__name__}")
                    try:                          # the body state at the failure (lift and base), for the diagnosis
                        lift = {c.name.name: round(float(c.position), 3) for c in k.world.connections
                                if c.name.name in ("lift_0_lower_joint", "lift_0_upper_joint")}
                        base = k.pr2.root.global_pose.to_np()[:3, 3].round(3).tolist()
                        K.say(f"   at the failure: lift {lift}, base {base} (at the step's start "
                              f"{getattr(k, '_step_start_base', None)}); root body {k.pr2.root.name.name}")
                    except Exception as d:
                        K.say(f"   at the failure: state not readable ({type(d).__name__})")
                    raise
        k.perform = _perform
    else:
        k.perform = lambda steps: perform_steps(k.world, k.pr2, steps, extensions=[viz.progress()],
                                                collision_avoidance=COLLISION_AVOIDANCE)
    if os.environ.get("AVOCADO_NO_MOTION"):          # decision benchmark: no motion planning (vignette_bench.py)
        k.perform = lambda steps: None
        K.say("AVOCADO_NO_MOTION: motions are not planned (decision mode)")
    if K.GARMI:     # the episode starts with GARMI parked, lift at mid height: the spawn configuration (all arm joints
        # zero, arms stretched forward) lies inside the counter, and collision-avoiding motions cannot start from it.
        # This sets the initial condition once, before the physics monitor watches; it is not a motion of the episode.
        from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
        from semantic_digital_twin.datastructures.definitions import TorsoState
        perform_steps(k.world, k.pr2, [ParkArmsAction(arms=k.pr2.all_arms), MoveTorsoAction(torso_state=K.GARMI_LIFT)],
                      collision_avoidance=False)
        K.say("initial condition: GARMI parked, lift at mid height")
        import bws_physics
        pairs = bws_physics.allow_structural_self_overlaps(k)
        K.say(f"structural self-overlaps allowed ({len(pairs)}): {'; '.join(pairs)}")
        bws_physics.allow_task_contacts(k)
        if os.environ.get("AVOCADO_CA_ALLOW_ALL") == "1":        # diagnosis: collision avoidance on, every pair allowed
            from semantic_digital_twin.collision_checking.collision_rules import AllowAllCollisions
            with k.world.modify_world():
                k.world.collision_manager.add_ignore_collision_rule(AllowAllCollisions())
        K.say(f"work-surface margin {bws_physics.WORK_SURFACE_BUFFER * 1e3:.0f} mm: {bws_physics.work_surface_margin(k)}")
        K.say("task contacts declared to collision avoidance: tools and hands with the avocado, hands with tools")
    if os.environ.get("AVOCADO_PHYSICS_CHECK", "1") == "1":   # the BWS invariant: no penetration (cram/bws_physics.py)
        import bws_physics
        bws_physics.attach(k)
        K.say("physics monitor: penetration checks on every 4th simulated state")
    serve_lab(k, viz)
    viz.publisher.pacing.interval = 1 / 120        # the kinematic simulation runs faster than real time: denser frames
    RemovedPieces(k, viz.publisher)
    K.say(f"avocado lab live on {viz.url()}  (viewer: ?live=http://127.0.0.1:{LIVE_PORT})")
    if args.do:
        k.lab_steps = []                    # each command's wall-clock window: robot time per step (cram/robot_time.py)
        for n in args.do.split(","):
            k._last.clear()
            t0 = time.time()
            k.request(k.commands[n])
            k.serve(stop_when_idle=True)
            k.lab_steps.append(dict(command=n, t0=t0, t1=time.time(), status=k.commands[n].status[:160]))
        for c in k.commands.values():
            K.say(f"   {c.label:36s} last: {c.status[:120]}")
        if k.node is not None:
            for m in k.node.monitoring:
                K.say(f"STEP {m.step:28s} {m.verdict:12s} {m.measured[:90]}")
        for st in k.theory.steps:
            K.say(f"AXIOM {st['event']:13s} {st['verdict']:30s} branch {st['branches']} +{st['added']} -{st['removed']}")
        viz.stop()                          # writes the __recording__ bundle (completed by RemovedPieces)
        K.say(f"saved as {save_recording(args.name)}")
        return k
    threading.Thread(target=k.serve, daemon=True).start()
    ControlPage(k, viz).serve_forever()

if __name__ == "__main__":
    main()
