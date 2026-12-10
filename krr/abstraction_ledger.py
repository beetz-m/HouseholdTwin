"""The abstraction ledger (author decision 2026-12-07, docs/SDT_CORE_PLAN.md).

Method: views disagree because of abstractions, idealizations and discretizations. For a correctness proof task, find
the abstraction that removes the disagreement relevant to the task (its cone of influence), prove under the
assertions that abstraction needs, and then check that those assertions are reasonable. A disagreement that no
refinement relation explains is a MODEL CONFLICT, kept as competing hypotheses and decided by evidence, never
axiomatized away.

Every assertion is checked in up to three ways, plus one guard against assumption shopping:
    finer    holds in a finer model (simulation: refuted exactly by one counterexample, otherwise bounded)
    belief   certified probability under the robot's belief, P_B(assertion) >= 1 - b (the proof becomes b-sound)
    monitor  watched at run time; a violation is a surprise that blames the view's validity range
    scope    the share of the fruit population (or of the belief's mass) that satisfies the assertion;
             assertions are declared before the proof, never fitted after it

    python -m krr.abstraction_ledger      -> docs/ABSTRACTION_LEDGER.md (generated; edit this file)
"""
from __future__ import annotations

from pathlib import Path

# view -> (what it is, where, abstraction it makes)
VIEWS = {
    "V-table": ("discrete action table (L3)", "ResearchSpace .../scripts/avocado_axioms_eval.py AXIOMS",
                "fluents and outcome branches instead of continuous state; damage fluents projected out of the theorem "
                "graph; quarters lifted in order"),
    "V-scm": ("causal model + its belief (B)", "food/avocado_scm.py, food/avocado_emulation.py",
              "laws as parametric hypotheses; per-fruit mechanism factors U_G, U_tau; event-level outcomes, no flows"),
    "V-register": ("register particle filter (A)", "food/avocado_belief.py",
                   "adhesion a function of ripeness only; measurement errors absorb what the laws leave out"),
    "V-template": ("scene-graph template, MuJoCo/PhysX", "food/avocado_sgt.py, food/sgt_writers.py",
                   "rigid pieces joined by breakable bonds; no fracture physics"),
    "V-render": ("renderer (expected images)", "scripts/render_items.py",
                 "appearance of template states for a given camera"),
    "V-laws": ("process laws over material functions (the twin's world)",
               "food/avocado_materials.py, food/avocado_process.py, food/avocado_vignette.py",
               "quasi-static; strengths instead of fracture energies; per-fruit lognormal factors on interface and flesh "
               "strength; the crack takes one path"),
    "V-core": ("SDT core belief", "food/avocado_core.py",
               "geometry filter x causal model as a mixture over geometry draws"),
}

# id -> view, assertion, kind, finer, belief, monitor, scope, status, note
#   kind: abstraction | idealization | discretization | model-conflict
#   status: holds | false | unchecked | conflict | partly
ASSERTIONS = {
    "A-exist": ("V-table", "a piece exists exactly as EC3b says (fruit as remainder until the third lift; slicing "
                "consumes the half)", "abstraction",
                "EC28-EC30 on the physics state graph: hold (the earlier EC3b failed all three)", "-", "-",
                "all states of the action table", "holds",
                "revised 2026-12-07 after the checks refuted the earlier rule"),
    "A-entity-component": ("V-template", "an entity is a connected component of the bond graph over the template's "
                           "rigid bodies (a scored fruit = two halves and the seed, bonded)", "abstraction",
                           "agrees with the L3 existence rule EC3b in 316/316 reachable states (after EC3b's second "
                           "revision: the third lift divides the remainder into Q3 and Q4)", "-", "-",
                           "all reachable template states", "holds", "tools/lineage_eval.py part A"),
    "A-generic-slice": ("V-table", "one generic slice piece stands for the slices of both halves", "abstraction",
                        "template: one half's peel marked the other half's later slices peeled; their skin (14.2 g) "
                        "belonged to no piece - EC28/EC31 failed in 16 of 1903 transitions", "-", "-", "-", "false",
                        "replaced 2026-12-07 by A-slice-by-half"),
    "A-slice-by-half": ("V-table", "slices are named by their half (HalfA_Slice1 .. HalfB_Slice4) and exist once that "
                        "half is sliced", "abstraction",
                        "template: 438/438 states agree with L3, EC28-EC31 hold in 2649/2649 transitions and 399/399 "
                        "simulated divisions", "-", "-", "all reachable template states", "holds",
                        "recorded slices are assigned to halves in slicing order; the four torn -> slices episodes "
                        "classify as repaired again"),
    "A-frame-template": ("V-template", "each update rule writes only its declared TemplateState cells "
                         "(food/avocado_lineage.RULES)", "abstraction",
                         "0 violations in 1800 simulated steps with the real laws (60 episodes)", "-",
                         "checked on every simulated step", "all simulated steps", "holds",
                         "the read sets give the cones of influence (meta-theorem T3)"),
    "A-ec7-named": ("V-table", "EC7 (a piece is acted on only while it exists) needs checking only for steps that name "
                    "a piece", "abstraction",
                    "fault injection F1 (the twist leaves Whole(Avocado)) re-enabled CutRoundSeed on separated halves "
                    "unseen; with implicit patients the EC7 theorem on the physics graph found SlicePiece re-applicable "
                    "to a sliced half (504 edges) and SqueezeTest/Waiting enabled after the third lift", "-", "-", "-",
                    "false", "replaced 2026-12-07 by implicit patients; the three preconditions now include the "
                    "patient's existence; no recorded episode changes class"),
    "A-cavity-host": ("V-table", "PeelSeedCoat acts on the cavity's host: HalfA, or HalfA's slices once it is sliced "
                      "(TestaIn(Cavity) names a place, not a piece)", "abstraction",
                      "template: slice regions carry the seed coat; EC7 holds on all 2649 transitions with it (120 "
                      "failures with HalfA as patient)", "-", "-", "all reachable template states", "holds", ""),
    "A-effect-local": ("V-table", "a step adds facts only about its patients, their derived pieces or the fruit's parts "
                       "(mesocarp, cavity, seed); it may remove its ancestors' facts", "abstraction",
                       "holds on all 2649 template transitions; catches fault F4 (a peel that marks another piece)",
                       "-", "-", "all reachable template states", "holds",
                       "the frame contract at the fluent level (A-frame-template is the cell level)"),
    "A-seed-holder": ("V-table", "the seed is in a piece that exists (SeedIn(x) -> Exists(x))", "abstraction",
                      "fails in 64 of 438 template states: between the third and the fourth quarter lift the table "
                      "keeps SeedIn(Avocado) and Whole(Avocado) though EC3b has divided the fruit into Q3 and Q4",
                      "-", "-", "-", "false",
                      "inert after the precondition fixes (no enabled action reads them; fault F3, the same kind of "
                      "stale fluent, is inert); the fix moves the seed to Q4 at the third lift and touches the "
                      "template's bond kinds and the run reconstruction - open"),
    "A-project": ("V-table", "damage fluents can be projected out of the theorem graph",
                  "abstraction", "syntactic: no precondition and no prohibition reads them", "-", "-", "all", "holds",
                  "re-check whenever a precondition or prohibition changes"),
    "A-geom-known": ("V-scm", "the fruit's geometry is known", "idealization",
                     "core_eval: B's 90 % ripeness coverage after pitting 0.93 on true geometry, 0.85 on prior "
                     "geometry", "not available to a robot: geometry is hidden until measured", "-", "-", "false",
                     "replaced in the core by estimation (calliper, scale, seed length) with a geometry mixture"),
    "A-skin-cut": ("V-scm", "skin cut resistance is 2.25 N/mm (geometry_of default)", "idealization",
                   "register: random, lognormal median 0.45 N/mm (ANALOGUE); core v1 coverage 0.71 with the default",
                   "-", "-", "-", "false", "core draws it per component; geometry_of now requires the value (no default, "
                   "author decision 2026-12-07)"),
    "A-sigU-0": ("V-register", "seed adhesion is a function of ripeness (no per-fruit factor)", "idealization",
                 "world model has sd 0.3 (log); removing it changes the A/B contradictions 26 -> 28 of 199",
                 "-", "-", "-", "false", "false in the world model, but not what makes A and B disagree"),
    "A-torque-30": ("V-register", "twist-torque readings have 30 % error (vs 5 % in B)", "idealization",
                    "equalizing it leaves the contradictions at 26", "-", "-", "-", "partly",
                    "an error budget that absorbs model error; not a sensor property"),
    "A-squeeze-20": ("V-register", "squeeze stiffness has about 20 % error (vs 10 % log in B)", "idealization",
                     "equalizing it narrows the ripeness gap after the squeeze 0.21 -> 0.13; twist contradictions "
                     "unchanged", "-", "-", "-", "partly", ""),
    "A-perc-0": ("V-register", "the robot never misperceives an outcome (B: 5 %)", "idealization",
                 "removing misperception from world and B: contradictions 26 -> 21", "-", "-", "-", "partly", ""),
    "A-no-cut-model": ("V-register", "the cut force carries no information about the fruit (A has no cut model; B "
                       "reads ripeness and skin from it)", "idealization",
                       "with the measurement noise equalized, removing the cut evidence from B: contradictions 20 -> 14, "
                       "ripeness interval widths A/B 1.41/1.25 (were 1.41/1.01)", "-", "-", "-", "false",
                       "A ignores an informative channel; its posterior is wider and its P(clean) less sharp"),
    "A-laws-same": ("V-register", "A's twist laws equal B's (seed adhesion, torque, clean twist) under the coded laws",
                    "abstraction", "checked numerically: ratio 1.000 at every ripeness 1-5; rechecked 2026-12-08 after the laws "
                    "changed to hypothesis B (interface strength ratio 1.000; P(clean) of the register filter vs the causal "
                    "model marginalised over U_tau agree to 1e-4 at stages 1.5-4)", "-", "-", "all", "holds",
                    "the phase-0 disagreement is NOT a law conflict (corrected 2026-12-07); torque likelihoods still differ "
                    "(A-torque-30)"),
    "A-bond-cap": ("V-template", "a bond breaks when the load reaches its capacity", "abstraction",
                   "MuJoCo: 198/198 configurations at rest (rebuilt 2026-12-07; was 76/76); twist 1.01, spoon 0.89, "
                   "pit 0.97 x capacity", "-", "-", "the 198 template configurations", "holds", ""),
    "A-template-range": ("V-template", "every state the robot can reach has a built configuration (the template's "
                         "validity range is the 198 configurations of the 438 reachable states)", "abstraction",
                         "438/438 reachable states in the package index, 0 stale, after the 2026-12-07 precondition "
                         "fixes (the package is gitignored: rebuild with food/avocado_sgt.py, then recheck)", "-",
                         "not monitored: a state outside the index is built on demand by build_state, unchecked (MuJoCo rest and bond tests ran only on the 198)", "all reachable "
                         "states", "holds", ""),
    "A-no-fracture": ("V-template", "process laws stand in for fracture (cut, peel, scrape outcomes)",
                      "abstraction", "no finer model in the twin", "-", "-", "-", "unchecked",
                      "theorems about these outcomes are theorems about the law emulator"),
    "A-render-valid": ("V-render", "an expected image is valid for the observation (accept/reject thresholds)",
                       "abstraction", "evaluation used the same renderer (circular)", "-", "-", "-", "unchecked", ""),
    "A-colour-model": ("V-render", "the skin's colour follows the twin's colour model (skin_colour: ashton2006 L*/C* "
                       "path SOURCED, hue path and albedo factor ILLUSTRATIVE)", "idealization",
                       "no finer model; renders invert it under unseen light (coverage 0.98, sd 0.63, docs/COLOUR_ABS.md)"
                       " - that tests the inversion, not the model", "-", "-", "-", "unchecked",
                       "needs real photos with measured ripeness, or a second renderer for the light transport"),
    "A-board-reference": ("V-render", "the cutting board's reflectance is known and it is lit like the fruit",
                          "abstraction", "renders: recovers the skin albedo's chromaticity, a constant L* offset from "
                          "shading; with a clipping camera it failed (fixed by auto-exposure)", "-", "-",
                          "the 36 randomised training lights", "partly", "the robot must know its board"),
    "A-channels-indep": ("V-core", "geometry and mechanical evidence are conditionally independent given the fruit",
                         "abstraction", "merge of two logs = full log (test)", "-", "-", "all", "holds",
                         "an assumption of the measurement models, not of the world"),
    "A-grip-grid": ("V-core", "the strongest bruise-safe grip is chosen on a 0.5 N grid (0.5-40 N) and must be "
                    "certified within 2 % bruise risk (was: the belief's continuous 2 % quantile)", "discretization",
                    "hands fruit 1007: twist limit 0.074 N m vs 0.091 from the quantile (after fixing the grip query, "
                    "which had returned nothing for every instrument; the hybrid's 30 N minimum grip had masked it)",
                    "-", "-", "-", "partly", "certification is stricter than the quantile: limits can only drop; the "
                                             "0.5 N grid loses at most 0.5 N"),
    "A-mixture": ("V-core", "64 geometry draws represent the geometry posterior for the mechanical answers",
                  "discretization",
                  "core_eval v3 (200 fruit): mixture ESS 64 after the squeeze, median 20.9 after pitting, below the range "
                  "declared beforehand (ESS >= 8) for 24/198 fruit (down to 1.0); outside the range ripeness coverage is "
                  "not worse (0.958 vs 0.925 inside) and the P(coat) Brier difference is not significant (+0.0045, 95 % CI "
                  "-0.037..+0.066, n = 24)", "-", "CoreBelief.validity() at every question (recorded, not used to flag)",
                  "the 200-fruit population", "holds",
                  "a collapsed mixture means the evidence decided the geometry; the declared range has no demonstrated "
                  "teeth, so it does not flag answers (2026-12-07)"),
}

ASSERTIONS.update({
    "A-interface-softening": ("V-laws", "the seed-flesh interface loses strength by a process of its own, faster than "
                              "the flesh softens: tau_si(s) = tau_lo + (tau_hi - tau_lo) / (1 + exp((s - s_tau) / w)), "
                              "tau_hi 600 kPa, tau_lo 4 kPa, s_tau 2.2, w 0.3 (register interface_*; hypothesis B)",
                              "idealization",
                              "no finer model and no measurement (GAP: no interface strength found, 2026-12-04); bench: "
                              "torsion on halves held at the seed, seed pull-off (LAW_INVENTORY, mechanistic core)",
                              "-", "the twist's outcome against P(clean) (tear look; surprise rule)", "Hass, stages 1-5",
                              "unchecked",
                              "ILLUSTRATIVE, stated as an assumption (2026-12-08): the constants were chosen so that "
                              "the clean-release transition lies near the former clean_twist_stage; they encode kitchen "
                              "experience (unripe flesh clings), they do not derive it. Replaces the power law "
                              "tau0 (E/Eu)^0.7, which made the interface 6-14x weaker than the flesh at every stage"),
    "A-strength-form": ("V-laws", "the crack path is decided by strengths, tau_si U_si < kappa tau_f U_f, with kappa 1 "
                        "under torsion and x2 at a peel front (quarter, spoon)", "abstraction",
                        "competing: the fracture-energy form (avocado_materials RELEASE_FORM 'energy': interface iff "
                        "G_si < 0.25 G_flesh, effective strength sqrt(2 mu G / h)), same transition by construction; at a "
                        "1 N m limit and stage 2.8 the strength form gets 74 % stuck / 19 % torn, the energy form 21 % / 61 % "
                        "(tools/release_forms.py); kitchen experience (near-ripe fruit twists apart torn) and the length scales (l = E G / sigma^2 ~0.2-0.6 mm vs a 50 mm interface with a starting crack; docs/FLESH_MECHANICS_SOURCES.md) favour the "
                        "energy form; a cohesive-zone FEM or bench torsion would decide", "-", "-", "-",
                        "conflict", "kappa values ILLUSTRATIVE; the torque needed follows the path's strength, so a fruit "
                        "near the transition needs the flesh's strength (~1.5 N m at stage 2.8) to twist"),
    "A-squeeze-lognormal": ("V-register", "a stiffness reading is lognormal around the true stiffness (median), log sd "
                            "sqrt(ln(1 + rel^2)) with the instrument's relative error at the true stiffness",
                            "idealization", "replaces k (1 + N(0, rel)), which read k <= 0 for a 1 N hand press",
                            "simulation-based calibration (tests/test_squeeze_likelihood.py): posterior mean error "
                            "+0.014 +- 0.032 stage over 600 fruit (hand), |z| > 2 in 3 %; unnormalised likelihood -0.17, "
                            "former Gaussian -0.39", "-", "the instruments' noise models", "holds",
                            "the likelihood needs 1/sd per particle (the sd depends on the particle's stiffness)"),
})

ASSERTIONS.update({
    "A-hybrid-form": ("V-register", "which release form governs (strength or energy view of the effective strength) is a "
                      "latent of each fruit hypothesis, prior 0.5 (register release_form_prior_energy), updated by the "
                      "fruit's twist outcome, torque and stuck readings", "abstraction",
                      "identifiability (tools/hybrid_identify.py, self-consistent worlds): per fruit weak (mean log-LR "
                      "-0.20 / +0.18 per fruit in the strength / energy world); accumulated over fruit, 20 fruit decide "
                      "(beyond 0.95) in ~60 %, 40 fruit in ~90 %, never wrongly", "-", "-", "-", "partly",
                      "physically the form is a population property: the per-fruit latent must be carried across fruit "
                      "(population learning) to accumulate; the strength view stays the manipulation-level prior"),
    "A-one-flesh-factor": ("V-laws", "one per-fruit flesh factor U_f scales the flesh's shear strength, its fracture "
                           "energy and its cutting toughness alike (perfectly correlated)", "idealization",
                           "no finer model; cell-scale properties of one tissue are correlated, but not perfectly; a "
                           "bench set with cut force and twist torque on the same fruit would measure the correlation",
                           "-", "the cut's slope against the prediction", "-", "unchecked",
                           "it is what lets the cut inform the twist at all; even so the cut did not improve the twist "
                           "prediction (tools/cut_informs_twist.py)"),
    "A-layer-length": ("V-laws", "the energy view's length is the flesh layer between seed and skin, "
                       "tau_eff = sqrt(2 mu G / h)", "idealization",
                       "lap-joint form; a thin layer (h ~6 mm: small fruit, large seed) makes the energy view stiffer than "
                       "the strength view; a cohesive-zone FEM of the twist would check it", "-", "-", "-", "unchecked", ""),
    "A-stiffness-strength": ("V-laws", "between fruit of one stage, flesh strength scales with flesh modulus as "
                             "strength ~ modulus^0.75 (cellular solids); the modulus factor U_E = U_f^0.42 R has log sd "
                             "0.15 and correlates 0.56 with the flesh factor", "idealization",
                             "the exponent is an open-cell foam analogue, the spread within a stage a guess (GAP); a "
                             "bench set with a squeeze and a cut or shear test on the same fruit would measure both",
                             "-", "the squeeze against the cut force on the same fruit", "-", "unchecked",
                             "the only non-destructive route to the flesh strength before the cut "
                             "(docs/OBSERVABILITY_MAP.md); template and physics sim still use the stage modulus"),
})

CONFLICTS = {
    "C-clean-law": ("V-scm", "two hypotheses for clean release: ripeness threshold (H_clean A) vs interface mechanics "
                    "(H_clean B)", "kept in the belief as law hypotheses; decided by evidence (real fruit). Since "
                    "2026-12-08 the twin's world runs B (avocado_materials); A is a misspecified world of "
                    "tools/p1_sim_tests.py misspec"),
    "C-tau-law": ("V-scm", "two hypotheses for the interface strength: power law in modulus (H_tau A) vs logistic in "
                  "ripeness (H_tau B)", "kept in the belief as law hypotheses; decided by evidence (real fruit)"),
}

# proof or comparison task -> assertions it rests on, result, note
TASKS = {
    "EC-T1..T11 (chronicle theorems)": (["A-exist", "A-project"], "all hold on the action table",
                                        "domain theorems; relative to the action table"),
    "Coherence A vs B (phase 0)": (["A-laws-same", "A-sigU-0", "A-torque-30", "A-squeeze-20", "A-perc-0",
                                    "A-no-cut-model", "A-geom-known"],
                                   "26 contradictions of 199 -> 20 (noise and misperception equalized) -> 14 (and B "
                                   "without the cut evidence)",
                                   "no effect: geometry, per-fruit interface factor, A's resampling jitter, 20000 vs 3000 "
                                   "particles, the stuck cap; the remaining 14 (7 %) go with B's still narrower "
                                   "posterior - candidates: the torque of torn twists (B uses it, A not), lognormal vs "
                                   "Gaussian torque likelihood. Contradicting fruit lie at true ripeness 2.3-3.6, where "
                                   "P(clean) is steep"),
    "Entities, lineage, mass (phase 1 step 2)": (["A-entity-component", "A-exist", "A-slice-by-half",
                                                  "A-frame-template"],
                                                 "EC28-EC31 hold in 2649/2649 template transitions and 399/399 simulated "
                                                 "divisions; designator lineage = material lineage, no cycles",
                                                 "after replacing the generic slice (A-generic-slice false)"),
    "Core calibration (phase 1 step 1)": (["A-channels-indep", "A-mixture", "A-skin-cut", "A-geom-known"],
                                          "coverage 0.93 with estimated geometry",
                                          "replaced the two false assertions by estimation"),
    "Fault injection (phase 2 exit, tools/fault_injection.py)": (
        ["A-ec7-named", "A-cavity-host", "A-effect-local", "A-seed-holder", "A-frame-template", "A-entity-component"],
        "{FI}",
        "detection is relative to the unfaulted template (the seed-holder invariant fails there in 64 states); "
        "a wrong but well-formed law outcome (F10) is invisible to structural checks by construction"),
    "Phase A exit: release from materials (tools/matA_checks.py)": (
        ["A-interface-softening", "A-strength-form", "A-squeeze-lognormal"], "{MATA}",
        "the qualitative behaviour follows from the material ordering, whose constants are ILLUSTRATIVE"),
    "Route certification (krr/verdict)": (["A-bond-cap", "A-no-fracture", "C-clean-law", "C-tau-law"],
                                          "certified relative to the belief (Prop. 1)",
                                          "adequacy to real fruit unmeasured"),
}


def table():
    rows = ["| id | view | assertion | kind | finer model | belief | monitor | scope | status | note |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, (v, a, kind, fin, bel, mon, sc, st, note) in ASSERTIONS.items():
        rows.append(f"| {k} | {v} | {a} | {kind} | {fin} | {bel} | {mon} | {sc} | **{st}** | {note} |")
    return "\n".join(rows)


def _fault_summary():
    """The fault-injection result, read from its data file (never typed here)."""
    import json
    f = Path(__file__).resolve().parents[1] / "data" / "lineage" / "fault_injection.json"
    if not f.exists():
        return "not run"
    rows = [r for r in json.loads(f.read_text())["faults"] if r["fault"] != "F0 none"]
    by = {}
    for r in rows:
        by.setdefault(r["verdict"], []).append(r["fault"].split()[0])
    return "; ".join(f"{v} {len(x)}/{len(rows)} ({', '.join(x)})" for v, x in sorted(by.items()))


def _matA_summary():
    """The phase A qualitative checks, read from their data file (never typed here)."""
    import json
    f = Path(__file__).resolve().parents[1] / "data" / "matA" / "qualitative.json"
    if not f.exists():
        return "not run"
    r = json.loads(f.read_text())
    q1, q3 = r["Q1"], r["Q3"]
    return (f"P(clean twist) {q1['at_1_5']:.3f} at stage 1.5, {q1['at_4']:.3f} at 4 (Q1 {'met' if q1['met'] else 'NOT met'}); "
            f"outcomes independent of the derived p_clean (Q2 {'met' if r['Q2']['met'] else 'NOT met'}); torn quarter <= "
            f"torn twist at every stage (Q3 {'met' if q3['met'] else 'NOT met: ' + str(q3['stages_violated'])})")


def main():
    lines = ["# Abstraction ledger (generated by `python -m krr.abstraction_ledger`; edit `krr/abstraction_ledger.py`)",
             "", __doc__.split("\n\n")[1].strip(), "", "## Views", "",
             "| id | view | where | abstraction |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {a} | `{b}` | {c} |" for k, (a, b, c) in VIEWS.items()]
    lines += ["", "## Assertions", "", table(), "", "## Model conflicts (not axiomatized away)", "",
              "| id | view | conflict | treatment |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {v} | {c} | {t} |" for k, (v, c, t) in CONFLICTS.items()]
    lines += ["", "## Tasks and the assertions they rest on", "", "| task | rests on | result | note |",
              "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {', '.join(a)} | {r.replace('{FI}', _fault_summary()).replace('{MATA}', _matA_summary())} | {n} |" for k, (a, r, n) in TASKS.items()]
    out = Path(__file__).resolve().parents[1] / "docs" / "ABSTRACTION_LEDGER.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
