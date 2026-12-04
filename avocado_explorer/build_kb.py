"""
The avocado explorer's knowledge base: an OWL module about the Hass avocado (what it is made of, how its parts lie in
one another, what ripening changes, what the robot's preparation steps do to which part and what can go wrong) and the
A-box of one twin instance (avocado_4), generated from the twin's own sources:

  anatomy, masses, visibility   food/avocado.py Avocado.parts() and assets/food/avocado_4/instance.json
  nesting of the tissues        the shell construction in Avocado.parts(): each tissue is ML.hollow(outer, inner)
                                between two surfaces, so the part on the inner surface lies directly inside it
  register values               food/params.py AVOCADO (unit, value, status, source) and the instance's drawn values
  preparation steps, outcomes   food/schema.py AVOCADO actions and food/avocado_process.py (the twin's mechanics)

Writes build/avocado-tbox.ttl, build/avocado-abox.ttl and build/avocado-closure.ttl (the declared closure: the part
graph is complete by construction, so hasDirectPart, liesDirectlyInside and the steps' actsOn / reveals are declared
complete). Edit this script, not the Turtle.

    python avocado_explorer/build_kb.py         (any Python with numpy, scipy, rdflib; the assist stack has them)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from rdflib import BNode, Graph, Literal, Namespace, URIRef  # noqa: E402
from rdflib.collection import Collection  # noqa: E402
from rdflib.namespace import OWL, RDF, RDFS, XSD  # noqa: E402

AVO = Namespace("https://aicor.knowledge/household/avocado#")
DUL = Namespace("http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#")
SOMA = Namespace("http://www.ease-crc.org/ont/SOMA.owl#")
INSTANCE = "avocado_4"
INST = Namespace(f"https://aicor.knowledge/household/food/{INSTANCE}#")
BUILD = HERE / "build"

# ---------------------------------------------------------------------------------------------------- T-box: classes
# (class, superclass, comment, source). Part classes are the ones Avocado.parts() assigns (food:X -> avo:X).
CLASSES = [
    ("AnatomicalEntity", DUL.PhysicalObject, "A fruit or a part of one (the domain of parthood).", "food/partgraph.py"),
    ("Fruit", "AnatomicalEntity", "A ripened ovary with its seeds.", "botany"),
    ("Berry", "Fruit", "A fleshy fruit from one ovary whose whole pericarp is fleshy.", "botany"),
    ("Avocado", "Berry", "Persea americana fruit: a single-seeded berry.", "cs42; wikipedia avocado"),
    ("HassAvocado", "Avocado", "The Hass cultivar: pebbled skin that turns purple-black, 1.6 mm thick.", "uspto_pp14239"),
    ("FruitPart", "AnatomicalEntity", "An anatomical part of a fruit, a node of the twin's part graph.", "food/partgraph.py"),
    ("PericarpLayer", "FruitPart", "One of the three layers of the fruit wall.", "cs42"),
    ("Exocarp", "PericarpLayer", "The skin.", "cs42"),
    ("Mesocarp", "PericarpLayer", "The flesh.", "cs42"),
    ("Endocarp", "PericarpLayer", "The thin inner fruit wall next to the seed coat.", "cs42"),
    ("SkinLayer", "FruitPart", "A tissue layer of the exocarp.", "cs42"),
    ("Cuticle", "SkinLayer", "", "cs42"), ("Epidermis", "SkinLayer", "", "cs42"),
    ("Hypodermis", "SkinLayer", "", "cs42"), ("SkinParenchyma", "SkinLayer", "", "cs42"),
    ("StoneCellLayer", "SkinLayer", "", "cs42"),
    ("Lenticel", "FruitPart", "", "cs42"), ("PedicelRemnant", "FruitPart", "", "alder"),
    ("FleshBand", "FruitPart", "A third of the flesh's thickness, by colour.", "ashton2006"),
    ("VascularStrands", "FruitPart", "The six vascular strands, as one group.", "cs42"),
    ("VascularStrand", "FruitPart", "", "cs42"),
    ("Seed", "FruitPart", "", "botany"), ("AvocadoSeed", "Seed", "", "uspto_pp14239"),
    ("SeedCoatLayer", "FruitPart", "A layer of the seed coat.", "cs42"),
    ("Testa", "FruitPart", "The seed coat.", "cs42"),
    ("OuterTesta", "SeedCoatLayer", "", "cs42"), ("InnerTesta", "SeedCoatLayer", "", "cs42"),
    ("EmbryoPart", "FruitPart", "A part of the seed's embryo.", "cs42"),
    ("Cotyledon", "EmbryoPart", "", "cs42"), ("EmbryonicAxis", "EmbryoPart", "", "cs42"),
    ("Plumule", "EmbryoPart", "", "cs42"), ("Hypocotyl", "EmbryoPart", "", "cs42"), ("Radicle", "EmbryoPart", "", "cs42"),
    # what the robot can know about a part, and when
    ("Visibility", DUL.Quality, "When a part can be seen.", "food/partgraph.py observability"),
    # the robot's preparation steps, their outcomes and the process of ripening
    ("PreparationStep", DUL.Task, "A step of halving and pitting an avocado (food/schema.py AVOCADO actions).", "afm_howto"),
    ("SqueezeTest", "PreparationStep", "", "food/schema.py"), ("CutRoundSeed", "PreparationStep", "", "food/schema.py"),
    ("TwistApart", "PreparationStep", "", "food/schema.py"), ("RemoveSeed", "PreparationStep", "", "food/schema.py"),
    ("PeelSeedCoat", "PreparationStep", "", "food/avocado_process.py"), ("Scoop", "PreparationStep", "", "food/schema.py"),
    ("Outcome", DUL.Situation, "What a preparation step leaves (food/avocado_process.py ProcessOutcome.outcome).", "food/avocado_process.py"),
    ("NominalOutcome", "Outcome", "", "food/avocado_process.py"),
    ("FailureOutcome", "Outcome", "", "food/avocado_process.py"),
    ("Measurement", DUL.Quality, "A quantity a step lets the robot sense.", "food/avocado_process.py measured"),
    ("HiddenProperty", DUL.Quality, "A property of the fruit the robot cannot sense directly.", "food/schema.py"),
    ("Process", DUL.Process, "", "botany"), ("Ripening", "Process", "", "avo_au_stages; ashton2006"),
    ("Browning", "Process", "Enzymatic (PPO) browning of cut tissue.", "cs42; atk_browning"),
    ("RegisterEntry", DUL.InformationObject, "A row of the parameter register (food/params.py AVOCADO).", "food/params.py"),
    ("EvidenceStatus", DUL.Quality, "How a register value is supported.", "food/params.py"),
    ("Instrument", DUL.PhysicalObject, "A tool or effector a preparation step uses.", "cram/avocado_kitchen.py"),
    ("Knife", "Instrument", "", "cram/avocado_kitchen.py"), ("Spoon", "Instrument", "", "cram/avocado_kitchen.py"),
    ("CuttingBoard", "Instrument", "", "cram/avocado_kitchen.py"), ("Gripper", "Instrument", "", "cram/avocado_motions.py"),
    ("ParameterValue", DUL.Region, "The value one parameter has in this twin instance (drawn from the register).", "food/params.py sample"),
    # the live structures of the lab (individuals: avocado_explorer/live_kb.py from cram/avocado_structure.py)
    ("StructureEntity", DUL.Description, "An element of the robot's intentional, realization or causal structure "
     "(OKF action-ontology 01-intentional-causal-structure).", "okf action ontology"),
    ("Mission", "StructureEntity", "What the robot is asked to bring about, with servings and bounds (avocado_agent.py).", "cram/avocado_agent.py"),
    ("Bound", "StructureEntity", "A chance bound on an effect of the mission.", "cram/avocado_agent.py"),
    ("GoalBound", "Bound", "An effect to enforce: P(effect) >= minimum.", "cram/avocado_agent.py"),
    ("RiskBound", "Bound", "An effect to prevent: P(effect) <= maximum.", "cram/avocado_agent.py"),
    ("SafetyRule", "RiskBound", "A risk bound of 0 that is never traded for value.", "cram/avocado_agent.py"),
    ("Objective", "StructureEntity", "What the robot maximises among the plans that meet the bounds.", "cram/avocado_agent.py"),
    ("Strategy", "StructureEntity", "A way the plan keeps a risk under its bound (a plan dimension or a guard).", "cram/avocado_agent.py"),
    ("PlanChoice", "StructureEntity", "The plan the robot chose (mental simulation over the belief).", "cram/avocado_agent.py"),
    ("Decision", "StructureEntity", "Why this plan.", "cram/avocado_agent.py"),
    ("MotionPhase", "StructureEntity", "A motion phase of a designator: its parameters must be set when it starts.", "food/avocado_tasks.py"),
    ("PhaseParameter", "StructureEntity", "A parameter of a motion phase and the value chosen for this run.", "cram/avocado_kitchen.py"),
    ("Guard", "StructureEntity", "A constraint on the motion (force, torque, clearance).", "food/schema.py; cram/avocado_agent.py"),
    ("BeliefVariable", "StructureEntity", "A variable of the robot's particle belief about the avocado.", "food/avocado_belief.py"),
    ("StateAttribute", "StructureEntity", "A discrete state of the avocado (integrity, seed, seed coat).", "food/schema.py"),
    ("CausalLaw", "StructureEntity", "A law of the believed world that turns states and actions into effects.", "food/avocado_process.py; food/avocado_lifetime.py"),
    # the report's scenario (cram/avocado_vignette_run.py; plan W3)
    ("ScenarioScene", "StructureEntity", "One of the report's ten scenes as the robot played it, with its verdict.", "cram/avocado_vignette_run.py"),
    ("Utterance", "StructureEntity", "What the robot or the person said in a scene.", "cram/avocado_vignette_run.py"),
    ("RouteDecision", "Decision", "How to open the fruit (halve, quarter) or to decline, from the imagined outcomes under the robot's own limits.", "cram/avocado_vignette_run.py"),
    ("Commitment", "StructureEntity", "An announced change of the robot's own future conduct, tested by the next fruit like this one.", "cram/avocado_vignette_run.py"),
    ("ExperienceRecord", "StructureEntity", "A fruit the robot has handled: its believed ripeness and what it did.", "cram/avocado_vignette_run.py"),
]
# the preparation (quartering, slicing, peeling; pieces; end effectors; scenario findings; benchmark): prep_kb.py adds
# its classes and properties to these tables (new names only)
sys.path.insert(0, str(HERE))
import prep_kb as PREP  # noqa: E402
import change_kb as CHANGE  # noqa: E402

CLASSES += [(n, URIRef(s) if s.startswith("http") else s, c, src) for n, s, c, src in PREP.CLASSES + CHANGE.CLASSES]
DISJOINT = [["PericarpLayer", "SkinLayer", "FleshBand", "Seed", "SeedCoatLayer", "EmbryoPart", "Lenticel",
             "PedicelRemnant", "VascularStrand", "VascularStrands", "Testa"],
            ["NominalOutcome", "FailureOutcome"], ["Fruit", "FruitPart"],
            ["AnatomicalEntity", "PreparationStep", "Outcome", "Process", "Measurement", "HiddenProperty", "RegisterEntry",
             "Instrument"]] + PREP.DISJOINT + CHANGE.DISJOINT

# (property, kind, domain, range, characteristics, inverse, superproperty, comment)
OBJECT_PROPERTIES = [
    ("hasPart", "AnatomicalEntity", "FruitPart", ["transitive"], "isPartOf", None, "Parthood in the part graph."),
    ("hasDirectPart", "AnatomicalEntity", "FruitPart", [], "isDirectPartOf", "hasPart", "A child in the part graph."),
    ("liesInside", "FruitPart", "FruitPart", ["transitive"], "encloses", None, "Nesting of the tissue shells."),
    ("liesDirectlyInside", "FruitPart", "FruitPart", [], "directlyEncloses", "liesInside",
     "The part whose inner surface this part's outer surface is (Avocado.parts(): ML.hollow(outer, inner))."),
    ("hasVisibility", "FruitPart", "Visibility", ["functional"], None, None, "When the part can be seen."),
    ("revealedBy", "FruitPart", "PreparationStep", [], "reveals", None, "The step after which the part can first be seen."),
    ("actsOn", "PreparationStep", "FruitPart", [], "isActedOnBy", None, "A part the step's tool or grip works on."),
    ("stopsOn", "PreparationStep", "FruitPart", [], None, "actsOn", "The part that ends the step's motion."),
    ("measures", "PreparationStep", "Measurement", [], "isMeasuredBy", None, "What the step lets the robot sense."),
    ("informsAbout", "Measurement", "HiddenProperty", [], None, None, "The hidden property the measurement updates."),
    ("isPropertyOf", "HiddenProperty", "FruitPart", [], None, None, "The part the hidden property belongs to."),
    ("hasPossibleOutcome", "PreparationStep", "Outcome", [], "isOutcomeOf", None, ""),
    ("damages", "Outcome", "FruitPart", [], "isDamagedBy", None, "A part the outcome harms or spoils."),
    ("leavesOn", "Outcome", "FruitPart", [], None, None, "Where unwanted tissue stays after the outcome."),
    ("isFavouredBy", "Outcome", "HiddenProperty", [], None, None, "A hidden property that makes the outcome likely."),
    ("isRecoveredBy", "Outcome", "PreparationStep", [], "recovers", None, "A step that repairs the outcome."),
    ("follows", "PreparationStep", "PreparationStep", [], "isFollowedBy", None, "The step that comes directly before."),
    ("changes", "Process", "HiddenProperty", [], "isChangedBy", None, ""),
    ("affects", "Process", "FruitPart", [], "isAffectedBy", None, ""),
    ("usesInstrument", "PreparationStep", "Instrument", [], "isInstrumentOf", None, "A tool or gripper the step uses."),
    ("aboutPart", "RegisterEntry", "AnatomicalEntity", [], None, None, "The part a register entry describes."),
    ("hasEvidenceStatus", "RegisterEntry", "EvidenceStatus", ["functional"], None, None, ""),
    ("ofParameter", "ParameterValue", "RegisterEntry", ["functional"], None, None, ""),
    ("isValueOf", "ParameterValue", "AnatomicalEntity", [], "hasParameterValue", None, ""),
    # live structures
    ("hasGoalBound", "Mission", "GoalBound", [], "isGoalBoundOf", None, "An effect the mission must bring about."),
    ("hasScene", "Mission", "ScenarioScene", [], "isSceneOf", None, "A scene of the scenario run for the mission."),
    ("hasUtterance", "ScenarioScene", "Utterance", [], "isUtteranceOf", None, "What was said in the scene."),
    ("hasRouteDecision", "ScenarioScene", "RouteDecision", [], "isRouteDecisionOf", None, "The route decided in the scene."),
    ("appliesCommitment", "ScenarioScene", "Commitment", [], "isAppliedIn", None, "A commitment applied in the scene."),
    ("makesCommitment", "ScenarioScene", "Commitment", [], "isMadeIn", None, "A commitment announced in the scene."),
    ("hasRiskBound", "Mission", "RiskBound", [], "isRiskBoundOf", None, "An effect the mission must not cause."),
    ("hasObjective", "Mission", "Objective", [], None, None, ""),
    ("hasChosenPlan", "Mission", "PlanChoice", [], None, None, ""),
    ("hasDecision", "Mission", "Decision", [], None, None, ""),
    ("concernsOutcome", "Bound", "Outcome", [], None, None, "The step outcome the bound is about."),
    ("threatens", "RiskBound", "FruitPart", [], None, None, "The tissue the risk would harm or spoil."),
    ("concernsPart", "GoalBound", "AnatomicalEntity", [], None, None, "The tissue the goal is about."),
    ("isPreventedBy", "RiskBound", "Strategy", [], "prevents", None, "A strategy that keeps the risk under its bound."),
    ("riskDependsOn", "RiskBound", "HiddenProperty", [], None, None, "A hidden property that makes the risk likely."),
    ("realizedIn", "Strategy", "PlanChoice", [], None, None, "The plan the strategy is part of."),
    ("hasPhase", "PreparationStep", "MotionPhase", [], "isPhaseOf", None, ""),
    ("hasParameter", "MotionPhase", "PhaseParameter", [], None, None, ""),
    ("hasGuard", "MotionPhase", "Guard", [], None, None, ""),
    ("guardPrevents", "Guard", "RiskBound", [], None, None, "The risk the guard is there for."),
    ("chosenFrom", "PhaseParameter", "BeliefVariable", [], None, None, "The belief the value was chosen from."),
    ("estimates", "BeliefVariable", "HiddenProperty", [], None, None, "The hidden property the belief variable is about."),
    ("beliefAbout", "BeliefVariable", "AnatomicalEntity", [], None, None, "The part the belief variable describes."),
    ("stateOf", "StateAttribute", "AnatomicalEntity", [], None, None, ""),
    ("lawInput", "CausalLaw", "HiddenProperty", [], None, None, "What the law reads."),
    ("lawEffect", "CausalLaw", "RiskBound", [], None, None, "A risk the law decides."),
    ("lawAffects", "CausalLaw", "FruitPart", [], None, None, "The tissue the law acts in."),
] + PREP.OBJECT_PROPERTIES + CHANGE.OBJECT_PROPERTIES
DATA_PROPERTIES = [  # (property, domain, range)
    ("mass_g", "AnatomicalEntity", XSD.double), ("volume_cm3", "FruitPart", XSD.double),
    ("density_kgm3", "FruitPart", XSD.double), ("usdPath", "FruitPart", XSD.string), ("viewKey", "FruitPart", XSD.string),
    ("layerIndex", "FruitPart", XSD.integer), ("stepIndex", "PreparationStep", XSD.integer),
    ("unit", "RegisterEntry", XSD.string), ("registerValue", "RegisterEntry", XSD.string),
    ("registerSource", "RegisterEntry", XSD.string), ("numericValue", "ParameterValue", XSD.double),
    ("textValue", "ParameterValue", XSD.string), ("guard", "PreparationStep", XSD.string),
    ("massShareSourced", "FruitPart", XSD.string),
    ("sceneBody", None, XSD.string),     # no union domain: krrood types a union domain as each member
    ("label_text", "StructureEntity", XSD.string), ("effectName", "Bound", XSD.string),
    ("minProbability", "GoalBound", XSD.double), ("maxProbability", "RiskBound", XSD.double),
    ("predictedProbability", "Bound", XSD.double), ("isMet", "Bound", XSD.boolean),
    ("servings", "Mission", XSD.string), ("planText", "PlanChoice", XSD.string), ("utility", "PlanChoice", XSD.double),
    ("feasiblePlans", "PlanChoice", XSD.integer), ("comparedPlans", "PlanChoice", XSD.integer),
    ("reason", "Decision", XSD.string), ("dimension", "Strategy", XSD.string), ("setting", "Strategy", XSD.string),
    ("valueText", "PhaseParameter", XSD.string), ("limitText", "Guard", XSD.string),
    ("mean", "BeliefVariable", XSD.double), ("sd", "BeliefVariable", XSD.double), ("p05", "BeliefVariable", XSD.double),
    ("p95", "BeliefVariable", XSD.double), ("unitText", "BeliefVariable", XSD.string),
    ("stateValue", "StateAttribute", XSD.string), ("lawText", "CausalLaw", XSD.string),
    ("phaseIndex", "MotionPhase", XSD.integer),
    ("auditStatus", "Bound", XSD.string), ("observedText", "Bound", XSD.string),
    ("sceneIndex", "ScenarioScene", XSD.integer), ("verdict", "ScenarioScene", XSD.string),
    ("simplification", "ScenarioScene", XSD.string), ("sceneFact", "ScenarioScene", XSD.string),
    ("speaker", "Utterance", XSD.string), ("utteranceText", "Utterance", XSD.string),
    ("routeChosen", "RouteDecision", XSD.string), ("routeReason", "RouteDecision", XSD.string),
    ("pTornHalving", "RouteDecision", XSD.double), ("pStuckHalving", "RouteDecision", XSD.double),
    ("pTornQuartering", "RouteDecision", XSD.double), ("pStuckQuartering", "RouteDecision", XSD.double),
    ("twistTorqueCapNm", "RouteDecision", XSD.double),
    ("commitmentAction", "Commitment", XSD.string), ("commitmentReason", "Commitment", XSD.string),
    ("stageLow", "Commitment", XSD.double), ("stageHigh", "Commitment", XSD.double),
    ("handledStage", "ExperienceRecord", XSD.double), ("handledOutcome", "ExperienceRecord", XSD.string),
] + PREP.DATA_PROPERTIES + CHANGE.DATA_PROPERTIES
# defined classes: (class, comment, OWL equivalent as ('and', named, ('some', property, class)) etc.)
# (krrood turns a definition into a rule only when it is an intersection: hence FruitPart and ... throughout)
DEFINED = [
    ("EdiblePart", "A part of the flesh: what goes into the bowl.",
     ("and", "FruitPart", ("or", "Mesocarp", ("some", "isPartOf", "Mesocarp")))),
    ("SeedTissue", "The seed or a part of it.", ("and", "FruitPart", ("or", "AvocadoSeed", ("some", "isPartOf", "AvocadoSeed")))),
    ("SkinTissue", "The skin or a part of it.", ("and", "FruitPart", ("or", "Exocarp", ("some", "isPartOf", "Exocarp")))),
    ("RevealedByHalving", "A part first seen when the halves come apart.",
     ("and", "FruitPart", ("some", "revealedBy", "TwistApart"))),
    ("WorkedTissue", "A part some preparation step cuts, presses or lifts.",
     ("and", "FruitPart", ("some", "isActedOnBy", "PreparationStep"))),
    ("DamagedTissue", "A part some failure outcome harms.", ("and", "FruitPart", ("some", "isDamagedBy", "FailureOutcome"))),
    ("ViolatedBound", "A bound the chosen plan does not meet.", ("and", "Bound", ("value", "isMet", False))),
    ("MetBound", "A bound the chosen plan meets.", ("and", "Bound", ("value", "isMet", True))),
    ("RecoverableFailure", "A failure some step repairs.", ("and", "FailureOutcome", ("some", "isRecoveredBy", "PreparationStep"))),
]

# ---------------------------------------------------------------------------------------------------- the A-box tables
VISIBILITY = {"visible": "visible", "visible after cutting": "visible_after_cutting",
              "visible after halving": "visible_after_halving", "hidden": "hidden"}
# the step after which a part is first seen (food/avocado_process.py: the halves expose the cut face, the seed and the
# endocarp; removing the seed exposes the cavity and, if it stays there, the seed coat; the cotyledons and embryo stay
# inside the seed, which the robot puts aside whole)
REVEALED_BY = {"visible after cutting": "twist_apart", "visible after halving": "twist_apart"}
REVEALED_EXTRA = {"outer_testa": "remove_seed", "inner_testa": None}

STEPS = [  # (individual, class, step index, follows, comment)
    ("squeeze_test", "SqueezeTest", 1, None, "Press the fruit gently between the fingers and read the stiffness."),
    ("cut_round_seed", "CutRoundSeed", 2, "squeeze_test", "Pierce at the stem end, cut lengthwise down to the seed, turn the fruit once round."),
    ("twist_apart", "TwistApart", 3, "cut_round_seed", "Twist the two halves in opposite directions until they separate."),
    ("remove_seed", "RemoveSeed", 4, "twist_apart", "Lever the seed out of the half that holds it with a spoon."),
    ("peel_seed_coat", "PeelSeedCoat", 5, "remove_seed", "Lift seed-coat sheets left in the cavity with the spoon tip (corrective)."),
    ("scoop", "Scoop", 6, "remove_seed", "Scoop the flesh out of the skin."),
]
# what each step works on, stops on, measures (food/avocado_process.py; food/schema.py guards)
ACTS_ON = {"squeeze_test": ["exocarp", "mesocarp"],
           "cut_round_seed": ["exocarp", "stem_button", "mesocarp", "flesh_outer", "flesh_middle", "flesh_inner"],
           "twist_apart": ["mesocarp", "flesh_inner", "endocarp"],
           "remove_seed": ["seed", "endocarp", "outer_testa", "flesh_inner"],
           "peel_seed_coat": ["outer_testa", "flesh_inner"],
           "scoop": ["mesocarp", "flesh_outer", "flesh_middle", "flesh_inner", "stone_cell_layer"]}
STOPS_ON = {"cut_round_seed": ["outer_testa"]}
MEASUREMENTS = [  # (measurement, step, informs about, comment)
    ("stiffness", "squeeze_test", ["ripeness_stage"], "force-displacement under a bruise-safe grip"),
    ("blade_stop_depth", "cut_round_seed", ["seed_size"], "where the blade stops on the seed coat, round the fruit"),
    ("puncture_force", "cut_round_seed", ["skin_toughness"], "the force to pierce the skin at the stem end"),
    ("separation_torque", "twist_apart", ["ripeness_stage", "seed_adhesion"], "the torque at which the halves part"),
    ("flesh_on_seed_seen", "twist_apart", ["ripeness_stage"], "torn flesh stuck on the seed, seen in the cavity"),
    ("seed_lift_force", "remove_seed", ["seed_adhesion"], "the spoon's peak force when the seed comes out"),
    ("seed_coat_seen_in_cavity", "remove_seed", ["testa_side"], "seed-coat sheets left in the cavity"),
]
HIDDEN = [  # (hidden property, part, comment)
    ("ripeness_stage", "mesocarp", "stage 1..5 (avo_au_stages); sets firmness, adhesion, colour"),
    ("seed_size", "seed", "seed length and width"),
    ("seed_adhesion", "endocarp", "shear strength of the seed-flesh interface"),
    ("testa_side", "outer_testa", "which side the seed coat sticks to: seed or flesh"),
    ("skin_toughness", "exocarp", "puncture and cutting resistance of the skin"),
    ("bruise", "mesocarp", "pressure damage under the skin, visible after ~24 h"),
    ("skin_colour", "exocarp", "green to purple-black"),
]
OUTCOMES = [  # (outcome, step, nominal?, damages, leaves on, favoured by, recovered by, comment)
    ("scored", "cut_round_seed", True, [], [], [], [], "the cut goes fully round the seed"),
    ("partly_scored", "cut_round_seed", False, [], [], ["skin_toughness"], ["cut_round_seed"], "the blade stalled: an uncut bridge"),
    ("no_entry", "cut_round_seed", False, [], [], ["skin_toughness"], [], "the blade does not pierce the skin"),
    ("halved", "twist_apart", True, [], [], [], [], "clean separation at the seed-flesh interface"),
    ("halved_torn", "twist_apart", False, ["flesh_inner"], ["seed"], ["ripeness_stage"], [],
     "unripe flesh tears and stays on the seed"),
    ("stuck_twist", "twist_apart", False, [], [], ["ripeness_stage"], ["cut_round_seed"], "the halves do not part within the torque limit"),
    ("pitted", "remove_seed", True, [], [], [], [], "seed out, cavity clean"),
    ("pitted_testa_left", "remove_seed", False, [], ["flesh_inner"], ["testa_side"], ["peel_seed_coat"],
     "the seed coat sticks to the flesh and stays in the cavity"),
    ("pitted_gouged", "remove_seed", False, ["flesh_inner"], [], ["ripeness_stage"], [], "the spoon takes flesh from the cavity rim"),
    ("stuck_seed", "remove_seed", False, [], [], ["seed_adhesion"], [], "the seed does not lift within the force limit"),
    ("bruised", "squeeze_test", False, ["mesocarp"], [], ["ripeness_stage"], [], "pressing too hard bruises the flesh"),
    ("stiffness_read", "squeeze_test", True, [], [], [], [], "a bruise-safe stiffness reading"),
    ("cavity_clean", "peel_seed_coat", True, [], [], [], [], "the sheets are lifted"),
    ("testa_left", "peel_seed_coat", False, [], ["flesh_inner"], ["testa_side"], ["peel_seed_coat"], "sheets still in the cavity"),
    ("flesh_scooped", "scoop", True, [], [], [], [], "the flesh comes out of the skin"),
]
PROCESSES = [  # (process, class, changes, affects, comment)
    ("ripening", "Ripening", ["ripeness_stage", "skin_colour", "seed_adhesion"], ["exocarp", "mesocarp", "endocarp"],
     "softens the flesh (118 N -> 4.9 N penetrometer, stage 1 -> 5), darkens the skin, loosens the seed"),
    ("browning", "Browning", [], ["flesh_outer", "flesh_middle", "flesh_inner", "cotyledon_1", "cotyledon_2"],
     "cut flesh and cotyledons brown in air (PPO)"),
]
# the instruments of each step (cram/avocado_kitchen.py: squeeze with the left arm; the left gripper holds the fruit
# while the right arm cuts with the knife and twists; the right gripper holds the spoon)
INSTRUMENTS = [("knife", "Knife"), ("spoon", "Spoon"), ("cutting_board", "CuttingBoard"), ("left_gripper", "Gripper"),
               ("right_gripper", "Gripper")]
USES = {"squeeze_test": ["left_gripper"], "cut_round_seed": ["knife", "right_gripper", "left_gripper", "cutting_board"],
        "twist_apart": ["right_gripper", "left_gripper"], "remove_seed": ["spoon", "right_gripper"],
        "peel_seed_coat": ["spoon", "right_gripper"], "scoop": ["spoon", "right_gripper"]}
# what shows an individual in the CRAMERA kitchen scene (cram/avocado_world.py bodies; glob patterns over the free
# objects' names and the URDF link names). The kitchen's avocado is coarser than the part graph: one body per tissue
# group and piece (skin, three flesh bands, endocarp, seed coat), so every skin layer shows as the skin, the seed's
# inner parts as the seed body.
SCENE = {"fruit": ["avocado_*"], "exocarp": ["avocado_*skin"], "stem_button": ["avocado_*skin"],
         "lenticels": ["avocado_*skin"], "mesocarp": ["avocado_*flesh_*"], "vascular_strands": ["avocado_*flesh_*"],
         "flesh_outer": ["avocado_*flesh_outer"], "flesh_middle": ["avocado_*flesh_middle"],
         "flesh_inner": ["avocado_*flesh_inner"], "endocarp": ["avocado_*endocarp"], "seed": ["avocado_seed_*"],
         "seed_coat": ["avocado_*seed_coat"], "outer_testa": ["avocado_*seed_coat"],
         "knife": ["big-knife.stl"], "spoon": ["spoon.stl"], "cutting_board": ["cutting_board"],
         "left_gripper": ["pr2/l_gripper_*"], "right_gripper": ["pr2/r_gripper_*"]}
SCENE_OF_GROUP = {"Exocarp/": "exocarp", "Mesocarp/VascularStrands/": "vascular_strands", "Seed/": "seed"}

# register entry -> the part (or the whole fruit) it describes
PARAM_PART = {
    "skin_thickness": "exocarp", "skin_layers": "exocarp", "pebble_scale": "exocarp", "skin_density": "exocarp",
    "skin_colour_Lab": "exocarp", "skin_puncture_force": "exocarp", "skin_cut_resistance": "exocarp",
    "friction_skin_rubber": "exocarp", "stem_button_length": "stem_button",
    "flesh_density": "mesocarp", "flesh_E": "mesocarp", "flesh_poisson": "mesocarp", "flesh_bands_Lab": "mesocarp",
    "penetrometer_force": "mesocarp", "bruise_force_ratio": "mesocarp", "bruise_visible_after": "mesocarp",
    "flesh_cut_toughness_unripe": "mesocarp", "browning_rate_cut": "mesocarp", "browning_visible_dE": "mesocarp",
    "vascular_strands": "vascular_strands",
    "endocarp_thickness": "endocarp", "seed_adhesion_unripe": "endocarp", "clean_twist_stage": "endocarp",
    "seed_length": "seed", "seed_width_ratio": "seed", "seed_offset": "seed", "seed_density": "seed",
    "seed_coat_thickness": "seed_coat", "testa_adheres_to": "seed_coat", "testa_remnant_fraction": "seed_coat",
    "peel_coat_success": "seed_coat",
}
WHOLE = "whole"          # register entries about the whole fruit (length, ripening, storage ...)
MASS_SHARE = {"seed": "16 % (avocadosource) / 14 % (uspto_pp14239)", "exocarp": "12 % / 13 %", "mesocarp": "72 % / 73 %"}


def nesting(parts) -> list[tuple[str, str]]:
    """(inner, outer): the part on a shell's inner surface lies directly inside it. Read from Avocado.parts()'s
    construction: the skin layers are hollow(surface i, surface i+1) in order; the flesh bands lie between the
    stone-cell layer, the 2/3 and 1/3 band surfaces and the endocarp's outer face; the endocarp encloses the outer
    testa, the outer testa the inner, the inner testa the cotyledons (seed_mesh(0)) and the embryonic axis, which sits between the
    cotyledons on their split plane (embryo_c on the seed axis). The vascular strands are not nested: they run from the stem end through every flesh band and round the
    seed in the inner band (strand_path), so they are only parts of the mesocarp."""
    keys = {p.key for p in parts}
    chain = ["cuticle", "epidermis", "hypodermis", "skin_parenchyma", "stone_cell_layer", "flesh_outer", "flesh_middle",
             "flesh_inner", "endocarp", "outer_testa", "inner_testa"]
    out = [(chain[i + 1], chain[i]) for i in range(len(chain) - 1)]
    out += [("cotyledon_1", "inner_testa"), ("cotyledon_2", "inner_testa")]
    out += [(k, "inner_testa") for k in ("plumule", "hypocotyl", "radicle")]   # between the cotyledons, on the split
    missing = {a for pair in out for a in pair} - keys
    if missing:
        raise SystemExit(f"nesting names parts the part graph lacks: {sorted(missing)}")
    return out


def cls_of(part) -> str:
    return part.cls.split(":", 1)[1]


def build():
    from food import params as PR
    from food.avocado import Avocado

    inst = json.loads((ROOT / f"assets/food/{INSTANCE}/instance.json").read_text())
    avo = Avocado(seed=inst["seed"])
    parts = avo.parts()
    by_path = {p.path: p for p in parts}

    # ------------------------------------------------------------------------ T-box
    T = Graph()
    T.bind("avo", AVO), T.bind("dul", DUL), T.bind("owl", OWL)
    onto = URIRef(str(AVO)[:-1])
    T.add((onto, RDF.type, OWL.Ontology))
    T.add((onto, RDFS.comment, Literal("Hass avocado: anatomy, nesting, ripening, preparation steps and outcomes. "
                                       "Generated by HouseholdTwin avocado_explorer/build_kb.py.")))

    def C(name):
        return name if isinstance(name, URIRef) else AVO[name]

    for upper in (DUL.PhysicalObject, DUL.Quality, DUL.Task, DUL.Situation, DUL.Process, DUL.InformationObject, DUL.Region,
                  DUL.Plan, DUL.Description):
        T.add((upper, RDF.type, OWL.Class))
    for name, sup, comment, src in CLASSES:
        T.add((AVO[name], RDF.type, OWL.Class)), T.add((AVO[name], RDFS.subClassOf, C(sup)))
        T.add((AVO[name], RDFS.label, Literal(name)))
        if comment:
            T.add((AVO[name], RDFS.comment, Literal(comment)))
        T.add((AVO[name], AVO.source, Literal(src)))
    T.add((AVO.source, RDF.type, OWL.AnnotationProperty))
    for group in DISJOINT:
        n = BNode()
        T.add((n, RDF.type, OWL.AllDisjointClasses))
        Collection(T, (lst := BNode()), [AVO[x] for x in group])
        T.add((n, OWL.members, lst))

    def union(spec):
        names = spec.split("|")
        if len(names) == 1:
            return AVO[names[0]]
        u = BNode()
        T.add((u, RDF.type, OWL.Class))
        Collection(T, (lst := BNode()), [AVO[x] for x in names])
        T.add((u, OWL.unionOf, lst))
        return u

    for p, dom, rng, chars, inv, sup, comment in OBJECT_PROPERTIES:
        T.add((AVO[p], RDF.type, OWL.ObjectProperty))
        if dom:                          # no domain: krrood types a subject by the domain (valueStatus spans classes)
            T.add((AVO[p], RDFS.domain, union(dom)))
        T.add((AVO[p], RDFS.range, union(rng)))
        if comment:
            T.add((AVO[p], RDFS.comment, Literal(comment)))
        for c in chars:
            T.add((AVO[p], RDF.type, {"transitive": OWL.TransitiveProperty, "functional": OWL.FunctionalProperty}[c]))
        if sup:
            T.add((AVO[p], RDFS.subPropertyOf, AVO[sup]))
        if inv:
            T.add((AVO[inv], RDF.type, OWL.ObjectProperty)), T.add((AVO[inv], OWL.inverseOf, AVO[p]))
            T.add((AVO[inv], RDFS.domain, union(rng))), T.add((AVO[inv], RDFS.range, union(dom)))
            if "transitive" in chars:
                T.add((AVO[inv], RDF.type, OWL.TransitiveProperty))
    for inv_sub, inv_sup in (("isDirectPartOf", "isPartOf"), ("directlyEncloses", "encloses")):
        T.add((AVO[inv_sub], RDFS.subPropertyOf, AVO[inv_sup]))
    for p, dom, rng in DATA_PROPERTIES:
        T.add((AVO[p], RDF.type, OWL.DatatypeProperty))
        if dom:
            T.add((AVO[p], RDFS.domain, union(dom)))
        T.add((AVO[p], RDFS.range, rng))

    def expr(e):
        if isinstance(e, str):
            return AVO[e]
        op = e[0]
        if op == "value":
            r = BNode()
            T.add((r, RDF.type, OWL.Restriction)), T.add((r, OWL.onProperty, AVO[e[1]]))
            T.add((r, OWL.hasValue, Literal(e[2])))
            return r
        if op == "some":
            r = BNode()
            T.add((r, RDF.type, OWL.Restriction)), T.add((r, OWL.onProperty, AVO[e[1]]))
            T.add((r, OWL.someValuesFrom, expr(e[2])))
            return r
        n = BNode()
        T.add((n, RDF.type, OWL.Class))
        Collection(T, (lst := BNode()), [expr(x) for x in e[1:]])
        T.add((n, {"and": OWL.intersectionOf, "or": OWL.unionOf}[op], lst))
        return n

    for name, comment, e in DEFINED:
        T.add((AVO[name], RDF.type, OWL.Class)), T.add((AVO[name], RDFS.comment, Literal(comment)))
        T.add((AVO[name], OWL.equivalentClass, expr(e)))

    # ------------------------------------------------------------------------ A-box
    A = Graph()
    A.bind("avo", AVO), A.bind("inst", INST)
    fruit = INST["fruit"]
    A.add((fruit, RDF.type, AVO.HassAvocado)), A.add((fruit, RDFS.label, Literal(f"{INSTANCE} (Hass avocado, twin instance)")))
    A.add((fruit, AVO.mass_g, Literal(round(inst["whole"]["mass_g"], 3), datatype=XSD.double)))
    for v in VISIBILITY.values():
        A.add((AVO[v], RDF.type, AVO.Visibility))
    key_of = {}
    for p in parts:
        ind = INST[p.key]
        key_of[p.path] = p.key
        A.add((ind, RDF.type, AVO[cls_of(p)])), A.add((ind, RDFS.label, Literal(p.path.split("/")[-1])))
        A.add((ind, AVO.usdPath, Literal("/Food/Parts/" + p.path)))
        if p.doc:
            A.add((ind, RDFS.comment, Literal(p.doc)))
        A.add((ind, AVO.hasVisibility, AVO[VISIBILITY[p.observability]]))
        parent = by_path.get(p.path.rsplit("/", 1)[0]) if "/" in p.path else None
        A.add(((INST[parent.key] if parent else fruit), AVO.hasDirectPart, ind))
        rec = inst["parts"].get(p.path, {})
        for k, prop in (("mass_g", AVO.mass_g), ("volume_cm3", AVO.volume_cm3), ("density", AVO.density_kgm3)):
            if rec.get(k) is not None:
                A.add((ind, prop, Literal(round(float(rec[k]), 4), datatype=XSD.double)))
        if p.geom is not None:
            A.add((ind, AVO.viewKey, Literal(p.key)))
        if p.key in MASS_SHARE:
            A.add((ind, AVO.massShareSourced, Literal(MASS_SHARE[p.key])))
        rev = REVEALED_EXTRA.get(p.key, REVEALED_BY.get(p.observability))
        if rev:
            A.add((ind, AVO.revealedBy, INST[rev]))
    # groups without their own mesh: their mass is the sum of their parts (instance.json lists leaves only)
    for p in parts:
        if p.geom is None and not inst["parts"].get(p.path, {}).get("mass_g"):
            leaves = [q for q in parts if q.path.startswith(p.path + "/") and inst["parts"].get(q.path, {}).get("mass_g")]
            if leaves:
                A.add((INST[p.key], AVO.mass_g, Literal(round(sum(inst["parts"][q.path]["mass_g"] for q in leaves), 4),
                                                        datatype=XSD.double)))
    for i, (inner, outer) in enumerate(nesting(parts)):
        A.add((INST[inner], AVO.liesDirectlyInside, INST[outer]))
    for i, k in enumerate(["cuticle", "epidermis", "hypodermis", "skin_parenchyma", "stone_cell_layer", "flesh_outer",
                           "flesh_middle", "flesh_inner", "endocarp", "outer_testa", "inner_testa", "cotyledon_1"]):
        A.add((INST[k], AVO.layerIndex, Literal(i + 1, datatype=XSD.integer)))
    for ind, cls, idx, prev, comment in STEPS:
        A.add((INST[ind], RDF.type, AVO[cls])), A.add((INST[ind], AVO.stepIndex, Literal(idx, datatype=XSD.integer)))
        A.add((INST[ind], RDFS.comment, Literal(comment)))
        if prev:
            A.add((INST[ind], AVO.follows, INST[prev]))
    from food.schema import AVOCADO as SCHEMA
    for ind, cls, *_ in STEPS:
        g = SCHEMA["actions"].get(cls, {}).get("guard")
        if g:
            A.add((INST[ind], AVO.guard, Literal(g)))
    for step, ps in ACTS_ON.items():
        for p in ps:
            A.add((INST[step], AVO.actsOn, INST[p]))
    for step, ps in STOPS_ON.items():
        for p in ps:
            A.add((INST[step], AVO.stopsOn, INST[p])), A.add((INST[step], AVO.actsOn, INST[p]))
    for h, part, comment in HIDDEN:
        A.add((INST[h], RDF.type, AVO.HiddenProperty)), A.add((INST[h], AVO.isPropertyOf, INST[part]))
        A.add((INST[h], RDFS.comment, Literal(comment)))
    for m, step, about, comment in MEASUREMENTS:
        A.add((INST[m], RDF.type, AVO.Measurement)), A.add((INST[step], AVO.measures, INST[m]))
        A.add((INST[m], RDFS.comment, Literal(comment)))
        for h in about:
            A.add((INST[m], AVO.informsAbout, INST[h]))
    for o, step, nominal, dmg, leaves, fav, rec, comment in OUTCOMES:
        A.add((INST[o], RDF.type, AVO.NominalOutcome if nominal else AVO.FailureOutcome))
        A.add((INST[step], AVO.hasPossibleOutcome, INST[o])), A.add((INST[o], RDFS.comment, Literal(comment)))
        for p in dmg:
            A.add((INST[o], AVO.damages, INST[p]))
        for p in leaves:
            A.add((INST[o], AVO.leavesOn, INST[p]))
        for h in fav:
            A.add((INST[o], AVO.isFavouredBy, INST[h]))
        for s in rec:
            A.add((INST[o], AVO.isRecoveredBy, INST[s]))
    for ind, cls in INSTRUMENTS:
        A.add((INST[ind], RDF.type, AVO[cls])), A.add((INST[ind], RDFS.label, Literal(ind.replace("_", " "))))
    for step, tools in USES.items():
        for t in tools:
            A.add((INST[step], AVO.usesInstrument, INST[t]))
    for p in [None] + parts:
        k = "fruit" if p is None else p.key
        pats = SCENE.get(k)
        if pats is None and p is not None:
            pats = next((SCENE[v] for pre, v in SCENE_OF_GROUP.items() if p.path.startswith(pre)), None)
        for pat in pats or []:
            A.add((INST[k], AVO.sceneBody, Literal(pat)))
    for ind, _cls in INSTRUMENTS:
        for pat in SCENE[ind]:
            A.add((INST[ind], AVO.sceneBody, Literal(pat)))
    for pr, cls, ch, af, comment in PROCESSES:
        A.add((INST[pr], RDF.type, AVO[cls])), A.add((INST[pr], RDFS.comment, Literal(comment)))
        for h in ch:
            A.add((INST[pr], AVO.changes, INST[h]))
        for p in af:
            A.add((INST[pr], AVO.affects, INST[p]))
    statuses = sorted({v[2] for v in PR.AVOCADO.values()})
    for s in statuses:
        A.add((AVO["status_" + s.replace("-", "_")], RDF.type, AVO.EvidenceStatus))
    drawn = inst["hidden_params"]
    for name, (unit, val, status, src) in PR.AVOCADO.items():
        e = INST["reg_" + name]
        A.add((e, RDF.type, AVO.RegisterEntry)), A.add((e, RDFS.label, Literal(name)))
        A.add((e, AVO.unit, Literal(unit))), A.add((e, AVO.registerValue, Literal(str(val))))
        A.add((e, AVO.registerSource, Literal(src))), A.add((e, AVO.hasEvidenceStatus, AVO["status_" + status.replace("-", "_")]))
        part = PARAM_PART.get(name)
        A.add((e, AVO.aboutPart, INST[part] if part else fruit))
        if name in drawn:
            v = INST["val_" + name]
            A.add((v, RDF.type, AVO.ParameterValue)), A.add((v, AVO.ofParameter, e))
            A.add((v, AVO.isValueOf, INST[part] if part else fruit))
            x = drawn[name]
            if isinstance(x, (int, float)):
                A.add((v, AVO.numericValue, Literal(round(float(x), 4), datatype=XSD.double)))
            else:
                A.add((v, AVO.textValue, Literal(str(x))))

    # the preparation: new steps, outcomes, pieces, routes, end effectors, scenario findings, benchmark (prep_kb.py)
    prep = PREP.add_abox(A, INST, AVO, avo, {"status_" + s.replace("-", "_") for s in statuses})
    # how the steps change the structure: configurations, pieces, bonds, changes (change_kb.py, from the template)
    AC = Graph()                                         # its own file: only the explorer loads it (avokb.py)
    AC.bind("avo", AVO), AC.bind("inst", INST)
    prep.update({"structure_" + k: v for k, v in CHANGE.add_abox(AC, INST, AVO).items()})

    # inverses asserted, not left to the reasoner: krrood (assist stack, 0c462e6b73) infers an inverse only where the
    # inverse property already has a field, i.e. asserted values ("not inferred: the inverse property has no field on
    # this property's range class"); the generator knows both directions, so it states both
    for G_ in (A, AC):
        for p, _d, _r, _c, inv, _s, _m in OBJECT_PROPERTIES:
            if inv:
                for s, o in list(G_.subject_objects(AVO[p])):
                    G_.add((o, AVO[inv], s))

    # ------------------------------------------------------------------------ the declared closure
    K = Graph()
    K.bind("avo", AVO), K.bind("inst", INST)

    def complete(subject, prop, values):
        r = BNode()
        K.add((subject, RDF.type, r)), K.add((r, RDF.type, OWL.Restriction)), K.add((r, OWL.onProperty, prop))
        if values:
            c = BNode()
            Collection(K, (lst := BNode()), sorted(values))
            K.add((c, RDF.type, OWL.Class)), K.add((c, OWL.oneOf, lst)), K.add((r, OWL.allValuesFrom, c))
        else:
            K.add((r, OWL.allValuesFrom, OWL.Nothing))

    subjects = [fruit] + [INST[p.key] for p in parts]
    for s in subjects:   # the part graph is complete by construction: every part's direct parts, and what it lies in
        complete(s, AVO.hasDirectPart, list(A.objects(s, AVO.hasDirectPart)))
    for p in parts:
        s = INST[p.key]
        complete(s, AVO.liesDirectlyInside, list(A.objects(s, AVO.liesDirectlyInside)))
        complete(s, AVO.revealedBy, list(A.objects(s, AVO.revealedBy)))
        complete(s, AVO.isActedOnBy, list(A.subjects(AVO.actsOn, s)))
        complete(s, AVO.isDamagedBy, list(A.subjects(AVO.damages, s)))
    for o, *_ in OUTCOMES:
        complete(INST[o], AVO.isRecoveredBy, list(A.objects(INST[o], AVO.isRecoveredBy)))
    for ind, *_ in STEPS:
        complete(INST[ind], AVO.actsOn, list(A.objects(INST[ind], AVO.actsOn)))
        complete(INST[ind], AVO.hasPossibleOutcome, list(A.objects(INST[ind], AVO.hasPossibleOutcome)))
        complete(INST[ind], AVO.usesInstrument, list(A.objects(INST[ind], AVO.usesInstrument)))
    for ind, _cls in INSTRUMENTS:
        complete(INST[ind], AVO.isInstrumentOf, list(A.subjects(AVO.usesInstrument, INST[ind])))
    PREP.add_closure(A, complete, INST, AVO)
    # the explorer's closure: the lab's plus the change module's (over the union of both A-boxes)
    U = Graph()
    for t in A:
        U.add(t)
    for t in AC:
        U.add(t)
    K_lab = Graph()
    for t in K:
        K_lab.add(t)
    K_lab.bind("avo", AVO), K_lab.bind("inst", INST)
    CHANGE.add_closure(U, complete, INST, AVO)          # into K: the explorer's closure

    BUILD.mkdir(exist_ok=True)
    head = "# generated by avocado_explorer/build_kb.py (edit the script, not this file)\n"
    for g, name in ((T, "avocado-tbox.ttl"), (A, "avocado-abox.ttl"), (K_lab, "avocado-closure.ttl"),
                    (AC, "avocado-change-abox.ttl"), (K, "avocado-closure-explorer.ttl")):
        (BUILD / name).write_text(head + g.serialize(format="turtle"))
    summary = dict(instance=INSTANCE, classes=len(CLASSES) + len(DEFINED), parts=len(parts), triples_tbox=len(T),
                   triples_abox=len(A), closure_axioms=len(list(K.subjects(RDF.type, OWL.Restriction))),
                   register=len(PR.AVOCADO), drawn_values=sum(1 for n in PR.AVOCADO if n in drawn), **prep)
    (BUILD / "kb_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
