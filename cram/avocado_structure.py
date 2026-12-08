"""
The three structures of the avocado lab's current task, as the lab knows them right now (OKF action ontology,
01-intentional-causal-structure: Int(C), the realization, Caus):

- intention: the mission (servings), the goals to enforce (P >= min) and the risks to prevent (P <= max, safety rules
  at 0), the objective, the strategies that keep each risk under its bound, and the decision. Bounds, predictions and
  the decision are the goal-directed agent's (cram/avocado_agent.py: mission, decide(): mental simulation over the
  belief); before a mission has been planned the standard bounds are shown without predictions.
- realization: the chosen plan (its dimensions), and per designator the motion phases with the parameters chosen for
  this run (and the belief they were chosen from) and the guards on the motion.
- causal: what the robot believes about the avocado (particle belief: mean, sd, 90 % interval), its discrete state,
  and the causal laws of the believed world (food/avocado_process.py, food/avocado_lifetime.py) with what they read
  and which risks they decide.

Every element has an id in the live namespace; avocado_explorer/live_kb.py turns the structure into the knowledge
base's live A-box, so that KnowRob queries reach it and its visualization goals expand it in the panes.
"""
from __future__ import annotations

import hashlib
import json

LIVE = "https://aicor.knowledge/household/food/avocado_4/live#"

# agent effect -> (KB outcome, parts it harms or concerns, hidden properties that make it likely); read from
# avocado_agent.EFFECTS and the knowledge base's outcomes (avocado_explorer/build_kb.py OUTCOMES)
EFFECT_KB = {
    "halves_apart": ("halved", ["mesocarp"], ["ripeness_stage"]),
    "seed_out": ("pitted", ["seed"], ["seed_adhesion"]),
    "cavity_clean": ("cavity_clean", ["outer_testa"], ["testa_side"]),
    "flesh_intact": (None, ["flesh_inner", "flesh_middle", "flesh_outer"], ["ripeness_stage"]),
    "edible_at_service": (None, ["mesocarp"], ["ripeness_stage"]),
    "fresh_at_service": (None, ["flesh_outer", "flesh_middle", "flesh_inner"], []),
    "bruise": ("bruised", ["mesocarp"], ["ripeness_stage"]),
    "torn": ("halved_torn", ["flesh_inner"], ["ripeness_stage", "seed_adhesion"]),
    "gouge": ("pitted_gouged", ["flesh_inner"], ["ripeness_stage"]),
    "testa_left": ("pitted_testa_left", ["outer_testa"], ["testa_side"]),
    "hazard": (None, [], []),
    "blade_near_hand": (None, [], []),
    "spoiled": (None, ["mesocarp"], ["ripeness_stage"]),
    "browned": (None, ["flesh_outer", "flesh_middle", "flesh_inner"], []),
}

# strategy -> (risks it keeps under their bound, plan dimension, how); the plan dimensions are PlanOption's fields and
# the guards of the kitchen (avocado_agent.PlanOption, plan_hold; avocado_sdt.squeeze_force)
STRATEGIES = [
    ("strategy_force_bound", ["bruise"], "squeeze force",
     "squeeze with the strongest force whose bruise probability under the belief stays below 0.02"),
    ("strategy_spoon", ["hazard", "gouge"], "removal",
     "lever the seed out with a spoon along the seed coat instead of striking a knife into it"),
    ("strategy_hold_clear", ["blade_near_hand"], "hold",
     "hold the fruit where the holding gripper stays at least 10 mm from the blade's plane"),
    ("strategy_peel_coat", ["testa_left"], "peel seed coat", "lift seed-coat sheets left in the cavity with the spoon tip"),
    ("strategy_timing", ["torn", "gouge", "spoiled"], "when and where",
     "cut when the fruit is ripe enough to separate cleanly; keep it whole on the counter or in the fridge until then"),
    ("strategy_treatment", ["browned"], "kept half", "store a kept half with a treatment that slows browning"),
]

# causal laws of the believed world: (id, text, hidden properties read, risks decided, parts acted in)
LAWS = [
    ("law_ripening", "the ripeness stage advances at each fruit's own rate (x Q10 per 10 C); flesh modulus and "
     "penetrometer force fall with it (avocado_lifetime, avo_au_stages)", ["ripeness_stage"],
     ["spoiled", "torn", "gouge"], ["mesocarp"]),
    ("law_adhesion", "the seed-flesh interface softens by its own process (600 -> 4 kPa, midpoint stage 2.2); the "
     "crack runs along the interface when it is weaker than the flesh (strength competition with the fruit's own "
     "factors), else into the flesh, which stays on the seed (avocado_materials; ILLUSTRATIVE)", ["ripeness_stage", "seed_adhesion"], ["torn"], ["endocarp", "flesh_inner"]),
    ("law_bruise", "a squeeze bruises when its force exceeds 0.6 x the penetrometer force of the stage (hia2018)",
     ["ripeness_stage"], ["bruise"], ["mesocarp"]),
    ("law_cut", "cutting force = skin resistance x skin thickness + flesh toughness(stage) x depth; the blade stops on "
     "the seed coat (avocado_process)", ["skin_toughness", "seed_size"], [], ["exocarp", "mesocarp"]),
    ("law_testa", "the seed coat stays in the cavity when it adheres to the flesh (testa_adheres_to; cs42)",
     ["testa_side"], ["testa_left"], ["outer_testa"]),
    ("law_spoon_gouge", "the spoon takes flesh with P = 0.15 + 0.6 (1 - P(clean separation)) (avocado_process; ILLUSTRATIVE)",
     ["ripeness_stage"], ["gouge"], ["flesh_inner"]),
    ("law_browning", "cut flesh browns as dE = k sqrt(t) x treatment factor; visible at dE 5 (ILLUSTRATIVE)", [],
     ["browned"], ["flesh_outer", "flesh_middle", "flesh_inner"]),
]

# belief variable -> (hidden property it estimates, part it describes)
BELIEF_KB = {"ripeness_stage": ("ripeness_stage", "mesocarp"), "mass_g": (None, "fruit"), "length_L": (None, "fruit"),
             "diameter_D": (None, "fruit"), "seed_length": ("seed_size", "seed"),
             "skin_thickness": ("skin_toughness", "exocarp"), "penetrometer_N": ("ripeness_stage", "mesocarp"),
             "flesh_E_MPa": ("ripeness_stage", "mesocarp"), "ripening_rate": ("ripeness_stage", "mesocarp"),
             "bruised": ("bruise", "mesocarp"), "testa_adheres_to_flesh": ("testa_side", "outer_testa")}

# designators of the realization: step, type, phases (task model), parameters (name, how the value is chosen, belief),
# guards (text, risk)
REALIZATION = [
    ("squeeze_test", "SqueezeTest", ["open the left gripper beside the fruit", "close to contact", "press to the force",
                                     "read the displacement", "release"],
     [("force", "squeeze", ["penetrometer_N", "ripeness_stage"])],
     [("force <= 0.6 x the bruise force under the belief (P(bruise) < 0.02)", "bruise")]),
    ("cut_round_seed", "CutRoundSeed", None,
     [("blade path", "round the believed seed outline (the blade stops on the seed coat)", ["seed_length"]),
      ("F_max", "40 N", []), ("hold", "hold", [])],
     [("holding gripper >= 10 mm from the blade's plane", "blade_near_hand"), ("F <= 40 N, else the blade stalls", None)]),
    ("twist_apart", "TwistApart", None, [("T_max", "1.5 N m", ["ripeness_stage"])],
     [("T <= 1.5 N m, else stuck: re-cut the bridge", None)]),
    ("remove_seed", "RemoveSeed", None, [("method", "removal", []), ("F_max", "25 N", ["ripeness_stage"])],
     [("no knife strike into a held half (safety rule)", "hazard"), ("follow the seed coat with the spoon", "gouge")]),
]


def _f(x, nd=3):
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None


def structure(k) -> dict:
    """the three structures of the kitchen k (cram/avocado_kitchen.AvocadoKitchen) as they stand now"""
    import avocado_agent as AG
    node, agent = getattr(k, "node", None), getattr(k, "agent", None)
    mission = agent.mission if agent is not None else AG.mission("guacamole_now")
    chosen = getattr(agent, "chosen", None) if agent is not None else None
    P = getattr(chosen, "_P", None) if chosen is not None else None
    opt = getattr(chosen, "option", None) if chosen is not None else None

    audit = {a.effect: a for a in (agent.audits if agent is not None else [])}   # after execution: what happened
    goals, risks = [], []
    for b in mission.goals:
        out, parts, deps = EFFECT_KB.get(b.effect, (None, [], []))
        p = _f(P[b.effect]) if P else None
        au = audit.get(b.effect)
        goals.append(dict(id=f"goal_{b.effect}", effect=b.effect, text=AG.EFFECTS[b.effect][1], min=b.p, predicted=p,
                          met=None if p is None else p >= b.p, outcome=out, parts=parts, depends=deps,
                          observed=au.observed if au else None, audit=au.status if au else None))
    for b in mission.guards:
        out, parts, deps = EFFECT_KB.get(b.effect, (None, [], []))
        p = _f(P[b.effect]) if P else None
        strategies = [s[0] for s in STRATEGIES if b.effect in s[1]]
        au = audit.get(b.effect)
        risks.append(dict(id=f"risk_{b.effect}", effect=b.effect, text=AG.EFFECTS[b.effect][1], max=b.p, hard=b.hard,
                          predicted=p, met=None if p is None else p <= b.p, outcome=out, parts=parts, depends=deps,
                          strategies=strategies, observed=au.observed if au else None, audit=au.status if au else None))

    hold = getattr(k, "hold", None)
    force = None
    if node is not None:
        try:
            force, pb = node.squeeze_force()
        except Exception:  # noqa: BLE001 - a belief without the needed variables
            force = None
    settings = {"squeeze force": f"{force:.0f} N" if force else ("no safe force" if node is not None else "after detection"),
                "removal": opt.removal.replace("_", " ") if opt else "spoon (the lab's default)",
                "hold": ("clear of the blade plane" if hold is not None else "no clear hold found") if node is not None
                else "chosen at the cut",
                "peel seed coat": ("yes" if opt.peel_coat else "no") if opt else "if sheets are seen",
                "when and where": (f"cut after {opt.prepare_at_h:.0f} h, kept whole in the {opt.keep_whole_in}"
                                   if opt and opt.prepare_at_h else "cut now") if opt else "decided by a mission",
                "kept half": opt.kept_treatment.replace("_", " ") if opt else "none"}
    strategies = [dict(id=sid, risks=[f"risk_{r}" for r in rs if any(x["effect"] == r for x in risks)], dimension=dim,
                       setting=settings.get(dim, ""), text=txt) for sid, rs, dim, txt in STRATEGIES]
    dec = agent.decisions[-1] if agent is not None and agent.decisions else None
    feasible = sum(1 for r in agent.results if r.feasible) if agent is not None and agent.results else None
    intention = dict(
        mission=dict(id="mission", label=mission.label, servings=", ".join(f"{p} at +{h:.0f} h" for p, h in mission.servings),
                     source="chosen by the agent" if agent is not None else "the standard bounds (no mission planned yet)"),
        goals=goals, risks=risks, strategies=strategies,
        objective=dict(id="objective", text="maximise the expected eating quality x freshness of the servings, lowered "
                       "for torn flesh, gouges and seed coat left, among the plans that meet every bound; no safety "
                       "rule is ever traded"),
        decision=dict(id="decision", chosen=dec.chosen, why=dec.why) if dec else None)

    plan = dict(id="plan", text=chosen.plan if chosen is not None else "no plan chosen yet (run a mission)",
                utility=_f(chosen.utility) if chosen is not None else None,
                compared=len(agent.results) if agent is not None and agent.results else None, feasible=feasible,
                dims=dict(prepare_at_h=opt.prepare_at_h, keep_whole_in=opt.keep_whole_in, removal=opt.removal,
                          peel_coat=opt.peel_coat, kept_treatment=opt.kept_treatment) if opt else {})
    try:
        from food.avocado_tasks import TASKS
    except Exception:  # noqa: BLE001
        TASKS = {}
    designators = []
    for step, dtype, phases, params, guards in REALIZATION:
        phases = phases or TASKS.get(dtype, {}).get("steps", [])
        ps = []
        for name, how, from_belief in params:
            value = settings.get(how, how)
            ps.append(dict(id=f"param_{step}_{name.replace(' ', '_')}", name=name, value=value,
                           belief=[f"belief_{v}" for v in from_belief]))
        gs = [dict(id=f"guard_{step}_{i}", text=t, risk=f"risk_{r}" if r else None) for i, (t, r) in enumerate(guards)]
        designators.append(dict(step=step, type=dtype, current=getattr(node, "current_task", None) == dtype,
                                phases=[dict(id=f"phase_{step}_{i + 1}", index=i + 1, text=t,
                                             params=ps if i == 0 else [], guards=gs if i == 0 else [])
                                        for i, t in enumerate(phases)]))
    realization = dict(plan=plan, designators=designators)

    belief, state = [], []
    if node is not None:
        for v in node.variables:
            hidden, part = BELIEF_KB.get(v.variable, (None, "fruit"))
            belief.append(dict(id=f"belief_{v.variable}", variable=v.variable, mean=_f(v.mean), sd=_f(v.sd),
                               p05=_f(v.p05), p95=_f(v.p95), unit=v.unit, hidden=hidden, part=part))
        for attr, part in (("integrity", "fruit"), ("seed", "seed"), ("seed_coat", "outer_testa")):
            val = getattr(node, attr, None)
            if val is not None:
                state.append(dict(id=f"state_{attr}", attribute=attr, value=str(val), part=part))
        try:
            obs, ess = len(node.belief.history), _f(node.belief.ess(), 0)
        except Exception:  # noqa: BLE001
            obs, ess = None, None
    else:
        obs, ess = None, None
    laws = [dict(id=lid, text=t, inputs=ins, risks=[f"risk_{r}" for r in rs], parts=parts) for lid, t, ins, rs, parts in LAWS]
    causal = dict(detected=node is not None, belief=belief, state=state, observations=obs, ess=ess, laws=laws)

    out = dict(intention=intention, realization=realization, causal=causal)
    if getattr(k, "vignette", None):                 # the scenario (cram/avocado_vignette_run.py; plan W3)
        import avocado_vignette_run as VR
        me = VR.load_self_model()
        out["scenario"] = dict(scenes=[dict(id=r["id"], title=r["title"], verdict=r["verdict"], note=r.get("note", ""),
                                            facts=r.get("facts", [])[:12], lines=r.get("lines", []))
                                       for r in k.vignette],
                               route=dict(chosen=getattr(k, "route_taken", None), reason=getattr(k, "route_reason", None),
                                          probs=getattr(k, "route_probs", None), limits=getattr(k, "decision_limits", None)),
                               commitments=me.get("commitments", []), handled=me.get("handled", []),
                               applied=getattr(k, "applied_commitment", None))
    out["version"] = hashlib.sha1(json.dumps(out, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return out
