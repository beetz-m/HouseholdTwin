"""
The avocado preparation in the knowledge base: what build_kb.py adds beyond "what an avocado is made of".

  new steps, outcomes, laws   food/avocado_vignette.py: quarter_cut, pull_quarter (LiftQuarter), slice_piece (SliceInSkin),
                              peel_skin; their outcomes; VIGNETTE_PARAMS (value, unit, status DERIVED / ILLUSTRATIVE)
  routes, states, pieces      cram/avocado_vignette_run.py (choose_route, slice_route, slice_pieces, peel, finish): the
                              five ways the scenario takes the fruit (halve, quarter, recover by slicing, recover by
                              quartering, decline), the state after each step and the pieces in it; the pieces are the
                              kitchen's piece meshes (cram/meshes/avocado_4/manifest.json, cram/export_vignette_meshes.py)
  end effectors               food/end_effector.py: INSTRUMENTS, DESIGNS, END_EFFECTOR (value, unit, status SOURCED /
                              ILLUSTRATIVE / DERIVED / DESIGN, source key), the mined sources
                              (knowledge/mined/end_effector_candidates.json) and their review (knowledge/mined/reviews.json);
                              bruise forces per instrument and ripeness stage computed here with bruise_force (DERIVED)
  scenario findings           data/vignette_verdicts.json: per scene the best verdict over the GARMI runs and the
                              simplifications named in the runs
  benchmark                   data/benchmark/scoreboard.json (status SIMULATION) and the held-out records under
                              data/benchmark/heldout/<design>/ (where each design's decisions missed, DERIVED with
                              cram/vignette_bench.py score_fruit, the scoreboard's own scoring)

Nothing here renames anything of build_kb.py; every class and property is new. Individuals of the scenario use their
own classes (SceneFinding, not ScenarioScene), so the live A-box's scenes (live_kb.py) and these findings never mix.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rdflib import Literal
from rdflib.namespace import RDF, RDFS, XSD

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DUL_PLAN = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Plan"
DUL_DESC = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description"
DUL_SIT = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Situation"
DUL_OBJ = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#PhysicalObject"
DUL_INFO = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject"
DUL_REGION = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Region"
DUL_QUALITY = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality"
MESHES = ROOT / "cram/meshes/avocado_4/manifest.json"

# ---------------------------------------------------------------------------------------------------- T-box
# (class, superclass, comment, source); a superclass given as a full IRI is a DUL class
CLASSES = [
    ("QuarterCut", "PreparationStep", "A second lengthwise cut round the seed, perpendicular to the first: the fruit "
     "in four quarters.", "food/avocado_vignette.py quarter_cut"),
    ("LiftQuarter", "PreparationStep", "Roll a quarter off the seed from its free cut edge; the last quarter comes off "
     "with the seed in it.", "food/avocado_vignette.py pull_quarter"),
    ("SliceInSkin", "PreparationStep", "Cut a seed-free piece into lengthwise slices, skin on, down to the board.",
     "food/avocado_vignette.py slice_piece"),
    ("PeelSkin", "PreparationStep", "Peel the skin off a piece from the stem end, segment by segment, with feedback.",
     "food/avocado_vignette.py peel_skin"),
    ("PreparationRoute", DUL_PLAN, "A way the scenario takes the fruit from whole to served (or declines).",
     "cram/avocado_vignette_run.py"),
    ("RouteStep", DUL_DESC, "A step at its position on a route, with the state it leaves.", "cram/avocado_vignette_run.py"),
    ("PreparationState", DUL_SIT, "What the fruit is after a step on a route: the pieces lying on the board.",
     "cram/avocado_vignette_run.py swap"),
    ("StepReplacement", DUL_DESC, "A step that takes the place of another on a route, and why.",
     "food/avocado_vignette.py; cram/avocado_vignette_run.py"),
    ("Piece", DUL_OBJ, "A piece of the fruit a preparation step leaves: one of the kitchen's piece bodies "
     "(cram/meshes/avocado_4).", "cram/export_meshes.py; cram/export_vignette_meshes.py"),
    ("WholePiece", "Piece", "The uncut fruit as a kitchen body.", "cram/export_meshes.py"),
    ("Half", "Piece", "A half after twisting apart.", "cram/export_meshes.py"),
    ("Quarter", "Piece", "A quarter after the second cut round the seed, skin on.", "cram/export_vignette_meshes.py"),
    ("PeeledQuarter", "Piece", "A quarter without its skin.", "cram/export_vignette_meshes.py"),
    ("Slice", "Piece", "A lengthwise slice of a half, skin on.", "cram/export_vignette_meshes.py"),
    ("LooseSeed", "Piece", "The seed out of the fruit, in its coat.", "cram/export_meshes.py"),
    ("PieceTissue", DUL_OBJ, "One tissue of a piece (skin, a flesh band, endocarp, seed coat): a body of the kitchen "
     "and a mesh of the explorer.", "cram/export_vignette_meshes.py PARTS"),
    ("EndEffector", "Instrument", "An end effector of food/end_effector.py: what touches the fruit or holds the tool.",
     "food/end_effector.py INSTRUMENTS"),
    ("ForceProbe", "EndEffector", "A force-sensing plunger on the tool changer that presses the fruit.", "cram/garmi_tools.py"),
    ("ParallelGripperModule", "EndEffector", "A parallel gripper on a tool plate (Franka Hand).", "cram/garmi_tools.py"),
    ("FinRayGripper", "EndEffector", "Fin Ray soft fingers on the Franka Hand.", "cram/garmi_tools.py"),
    ("DexterousHand", "EndEffector", "A five-finger hand (Fourier 6-DoF).", "cram/garmi_tools.py"),
    ("ToolChanger", "EndEffector", "A rigid tool coupling: no slip term, the process limits stand.", "food/end_effector.py"),
    ("PR2Gripper", "EndEffector", "The PR2's parallel gripper with fingertip pressure arrays.", "food/end_effector.py"),
    ("ThumbAnchor", "EndEffector", "The human thumb press the register's bruise threshold is anchored to: the "
     "reference contact, not a device.", "food/end_effector.py; hia2018"),
    ("RobotDesign", DUL_DESC, "A GARMI variant (or the PR2): which end effector squeezes, holds, twists and holds the "
     "knife and the spoon.", "food/end_effector.py DESIGNS; cram/garmi_tools.py"),
    ("EndEffectorParameter", "RegisterEntry", "A row of the end-effector table (food/end_effector.py END_EFFECTOR).",
     "food/end_effector.py"),
    ("ProcessLawParameter", "RegisterEntry", "A constant of the new steps' laws (food/avocado_vignette.py VIGNETTE_PARAMS).",
     "food/avocado_vignette.py"),
    ("SourceCandidate", DUL_INFO, "A mined source of an end-effector value, with its review decision.",
     "knowledge/mined/end_effector_candidates.json; knowledge/mined/reviews.json"),
    ("RipenessStage", DUL_REGION, "A point of the Avocados Australia 1..5 ripeness scale.", "avo_au_stages"),
    ("BruiseLimit", DUL_REGION, "The force per contact at which an end effector bruises the fruit at a ripeness stage "
     "(DERIVED: food/end_effector.py bruise_force at build time).", "food/end_effector.py bruise_force"),
    ("Verdict", DUL_QUALITY, "How far a scene of the scenario runs: SHOWN, PARTLY, NOT REACHED.",
     "cram/avocado_vignette_run.py"),
    ("SceneFinding", "StructureEntity", "One of the report's ten scenes over all GARMI runs: its best verdict and the "
     "simplifications the runs name (data/vignette_verdicts.json).", "data/vignette_verdicts.json"),
    ("Simplification", "StructureEntity", "What a run names as not yet real in a scene.", "data/vignette_verdicts.json"),
    ("DesignBenchmark", "StructureEntity", "One design on the 30 held-out fruits (SIMULATION, decision mode).",
     "data/benchmark/scoreboard.json"),
    ("SceneScore", "StructureEntity", "The pass rate of one scene for one design over the held-out fruits.",
     "data/benchmark/scoreboard.json"),
    ("RouteTally", "StructureEntity", "How many held-out fruits a design took along a route.",
     "data/benchmark/scoreboard.json"),
    ("DecisionMiss", "StructureEntity", "Where a design's scene failed its truth-checked criterion, grouped by what went "
     "wrong (DERIVED from the held-out records with the scoreboard's own scoring).",
     "data/benchmark/heldout; cram/vignette_bench.py score_fruit"),
]
DISJOINT = [["AnatomicalEntity", "Piece", "PieceTissue", "Instrument"],
            ["WholePiece", "Half", "Quarter", "PeeledQuarter", "Slice", "LooseSeed"]]

OBJECT_PROPERTIES = [   # (property, domain, range, characteristics, inverse, superproperty, comment)
    ("producesPiece", "PreparationStep", "Piece", [], "isProducedBy", None, "A piece the step leaves on the board."),
    ("leavesPiece", "Outcome", "Piece", [], None, None, "A piece the outcome leaves (as the kitchen shows it)."),
    ("hasPieceTissue", "Piece", "PieceTissue", [], "isPieceTissueOf", None, "A tissue body of the piece."),
    ("ofTissue", "PieceTissue", "FruitPart", [], None, None, "The part of the part graph the piece's tissue is cut from."),
    ("pieceContains", "Piece", "FruitPart", [], "isContainedInPiece", None, "A tissue the piece still has (declared complete)."),
    ("peeledInto", "Quarter", "PeeledQuarter", [], "peeledFrom", None, "The same quarter without its skin."),
    ("cutFrom", "Piece", "Piece", [], "cutInto", None, "The piece this one was cut from."),
    ("hasRouteStep", "PreparationRoute", "RouteStep", [], "isRouteStepOf", None, ""),
    ("ofStep", "RouteStep", "PreparationStep", [], None, None, "The step at this position."),
    ("viaOutcome", "RouteStep", "Outcome", [], None, None, "The outcome the route takes the step through."),
    ("resultsIn", "RouteStep", "PreparationState", [], None, None, "The state the step leaves on this route."),
    ("onRoute", "PreparationStep", "PreparationRoute", [], "routeUsesStep", None, "A route the step is on (declared complete)."),
    ("hasFinalState", "PreparationRoute", "PreparationState", [], None, None, "What the route serves (or keeps)."),
    ("hasPiece", "PreparationState", "Piece", [], "isPieceIn", None, ""),
    ("replacesStep", "PreparationStep", "PreparationStep", [], "isReplacedBy", None, "A step this one takes the place of."),
    ("replacingStep", "StepReplacement", "PreparationStep", [], None, None, ""),
    ("replacedStep", "StepReplacement", "PreparationStep", [], None, None, ""),
    ("replacementRestsOn", "StepReplacement", "RegisterEntry", [], None, None, "A law constant the reason rests on."),
    ("isWorkedAroundBy", "Outcome", "PreparationRoute", [], "worksAround", None,
     "The route the scenario switches to after the outcome: same goal, other means."),
    ("outcomeRestsOn", "Outcome", "RegisterEntry", [], None, None, "A law constant that decides the outcome."),
    ("usedByStep", "ProcessLawParameter", "PreparationStep", [], "usesLawParameter", None, ""),
    ("aboutInstrument", "EndEffectorParameter", "EndEffector", [], "hasInstrumentParameter", None, ""),
    ("restsOnSource", "EndEffectorParameter", "SourceCandidate", [], "supports", None, "A mined source of the value."),
    ("servesStep", "EndEffector", "PreparationStep", [], "isServedBy", None,
     "A step the end effector does on some design (DESIGNS roles: squeeze, hold, twist, knife, spoon)."),
    ("isModelOf", "EndEffector", "Instrument", [], None, None, "A kitchen instrument the end-effector model describes."),
    ("squeezesWith", "RobotDesign", "EndEffector", [], None, None, ""),
    ("holdsWith", "RobotDesign", "EndEffector", [], None, None, "What holds the fruit while it is cut and twisted."),
    ("twistsWith", "RobotDesign", "EndEffector", [], None, None, "What twists the halves (and lifts the quarters)."),
    ("holdsKnifeWith", "RobotDesign", "EndEffector", [], None, None, ""),
    ("holdsSpoonWith", "RobotDesign", "EndEffector", [], None, None, ""),
    ("ofInstrument", "BruiseLimit", "EndEffector", [], "hasBruiseLimit", None, ""),
    ("atStage", "BruiseLimit", "RipenessStage", [], None, None, ""),
    ("bruisesTissue", "BruiseLimit", "FruitPart", [], None, None, "The tissue the pressure bruises."),
    ("valueStatus", None, "EvidenceStatus", [], None, None, "How a derived or simulated value is supported."),
    ("hasBestVerdict", "SceneFinding", "Verdict", ["functional"], None, None, "The best verdict over the runs."),
    ("hasSimplification", "SceneFinding", "Simplification", [], "isSimplificationOf", None, ""),
    ("sceneShowsPiece", "SceneFinding", "Piece", [], None, None, "A piece the scene puts on the board."),
    ("sceneInvolvesStep", "SceneFinding", "PreparationStep", [], None, None, ""),
    ("benchmarkOf", "DesignBenchmark", "RobotDesign", [], None, None, ""),
    ("hasSceneScore", "DesignBenchmark", "SceneScore", [], "isSceneScoreOf", None, ""),
    ("scoreForScene", "SceneScore", "SceneFinding", [], None, None, ""),
    ("hasRouteTally", "DesignBenchmark", "RouteTally", [], "isRouteTallyOf", None, ""),
    ("tallyRoute", "RouteTally", "PreparationRoute", [], None, None, ""),
    ("hasDecisionMiss", "DesignBenchmark", "DecisionMiss", [], "isDecisionMissOf", None, ""),
    ("missInScene", "DecisionMiss", "SceneFinding", [], None, None, ""),
    ("missChoseRoute", "DecisionMiss", "PreparationRoute", [], None, None, "The route the robot took."),
    ("missRuleRoute", "DecisionMiss", "PreparationRoute", [], None, None, "The route the decision rule gives on the true fruit."),
    ("missDependsOn", "DecisionMiss", "RegisterEntry", [], None, None,
     "A model constant the failed decision or outcome depends on (the squeeze reading's error model, the peel laws)."),
]
DATA_PROPERTIES = [   # (property, domain, range)
    ("pieceMesh", "PieceTissue", XSD.string), ("pieceBody", "PieceTissue", XSD.string),
    ("routePosition", "RouteStep", XSD.integer), ("servedAs", "PreparationRoute", XSD.string),
    ("replacementReason", "StepReplacement", XSD.string),
    ("citation", "SourceCandidate", XSD.string), ("sourceKind", "SourceCandidate", XSD.string),
    ("reviewDecision", "SourceCandidate", XSD.string), ("reviewNote", "SourceCandidate", XSD.string),
    ("stageValue", "RipenessStage", XSD.double), ("penetrometerN", "RipenessStage", XSD.double),
    ("bruiseForceN", "BruiseLimit", XSD.double), ("minGripN", "EndEffector", XSD.double),
    ("maxGripN", "EndEffector", XSD.double), ("contacts", "EndEffector", XSD.integer),
    ("findingIndex", "SceneFinding", XSD.integer), ("sceneTitle", "SceneFinding", XSD.string),
    ("runsAtBest", "SceneFinding", XSD.integer), ("runsTotal", "SceneFinding", XSD.integer),
    ("simplificationText", "Simplification", XSD.string), ("simplificationRuns", "Simplification", XSD.integer),
    ("passRate", "SceneScore", XSD.double), ("trials", "SceneScore", XSD.integer),
    ("fruitsScored", "DesignBenchmark", XSD.integer), ("bruisedFruits", "DesignBenchmark", XSD.integer),
    ("beliefSdAtExam", "DesignBenchmark", XSD.double), ("beliefMeanLow", "DesignBenchmark", XSD.double),
    ("beliefMeanHigh", "DesignBenchmark", XSD.double), ("examStageLow", "DesignBenchmark", XSD.double),
    ("examStageHigh", "DesignBenchmark", XSD.double), ("missesNearMargin", "DesignBenchmark", XSD.integer),
    ("twistCapNm", "DesignBenchmark", XSD.double),
    ("tallyCount", "RouteTally", XSD.integer),
    ("missCount", "DecisionMiss", XSD.integer), ("missUnit", "DecisionMiss", XSD.string),
    ("missText", "DecisionMiss", XSD.string), ("missWhy", "DecisionMiss", XSD.string),
]

# ---------------------------------------------------------------------------------------------------- the A-box tables
NEW_STEPS = [   # (individual, class, comment)
    ("quarter_cut", "QuarterCut", "Cut round the seed a second time, perpendicular to the first cut: the same force and "
     "stop-depth laws as the first cut; the fruit lies in four quarters on the seed."),
    ("lift_quarter", "LiftQuarter", "Roll each quarter off the seed from its free cut edge. A quarter's seed contact is "
     "half of a twisted half's and it fails at a peel front, so it needs about a quarter of the twist's torque; the last "
     "quarter comes off with the seed."),
    ("slice_piece", "SliceInSkin", "Cut a seed-free half (clean or torn) or a quarter into four lengthwise slices, skin "
     "on; very soft flesh mashes under the blade instead of being cut."),
    ("peel_skin", "PeelSkin", "Peel the skin from the stem end in ten segments; on flesh coming away with the skin lower "
     "the peel angle, and if it happens again finish the piece with the spoon."),
]
NEW_ACTS_ON = {"quarter_cut": ["exocarp", "mesocarp", "flesh_outer", "flesh_middle", "flesh_inner"],
               "lift_quarter": ["mesocarp", "flesh_inner", "endocarp", "seed"],
               "slice_piece": ["exocarp", "flesh_outer", "flesh_middle", "flesh_inner"],
               "peel_skin": ["exocarp", "flesh_outer"]}
NEW_STOPS_ON = {"quarter_cut": ["outer_testa"]}
NEW_USES = {"quarter_cut": ["knife", "cutting_board"], "slice_piece": ["knife", "cutting_board"], "peel_skin": ["spoon"]}
NEW_MEASUREMENTS = [   # (measurement, step, informs about, comment); reused ones only gain a step
    ("blade_stop_depth", "quarter_cut", None, None),
    ("quarter_lift_torque", "lift_quarter", ["seed_adhesion", "ripeness_stage"], "peak torque when a quarter comes off the seed"),
    ("flesh_on_seed_seen", "lift_quarter", None, None),
    ("stroke_force", "slice_piece", ["ripeness_stage"], "knife force per stroke (flesh toughness)"),
    ("slice_mash_seen", "slice_piece", ["ripeness_stage"], "a slice pushed aside instead of cut"),
    ("flesh_on_skin_seen", "peel_skin", ["ripeness_stage"], "flesh coming away with the skin, per segment"),
    ("strip_break_seen", "peel_skin", ["ripeness_stage"], "the skin strip breaks before it lets go of the flesh"),
]
# (outcome, step, nominal?, damages, leaves on, favoured by, recovered by, rests on (VIGNETTE_PARAMS keys), pieces, comment)
NEW_OUTCOMES = [
    ("quartered", "quarter_cut", True, [], [], [], [], [], ["quarter_1", "quarter_2", "quarter_3", "quarter_4"],
     "the second cut goes fully round the seed"),
    ("partly_quartered", "quarter_cut", False, [], [], ["skin_toughness", "ripeness_stage"], ["quarter_cut"], [], [],
     "the blade stalled on the second cut: an uncut bridge borders two quarters"),
    ("quarter_no_entry", "quarter_cut", False, [], [], ["skin_toughness"], [], [], [], "the blade does not pierce the skin"),
    ("quarter_clean", "lift_quarter", True, [], [], [], [], ["quarter_interface_fraction", "quarter_peel_front_factor"],
     ["quarter_1", "quarter_2", "quarter_3"], "the quarter comes off the seed at the seed-flesh interface"),
    ("quarter_torn", "lift_quarter", False, ["flesh_inner"], ["seed"], ["ripeness_stage"], [],
     ["quarter_clean_shift", "quarter_chunks_max", "chunk_embedded_fraction"], [],
     "the flesh tears: one or two chunks stay on the seed"),
    ("quarter_stuck", "lift_quarter", False, [], [], ["seed_adhesion", "ripeness_stage"], [],
     ["quarter_interface_fraction", "quarter_peel_front_factor"], [], "the quarter does not come off within the limits"),
    ("seed_in_quarter", "lift_quarter", True, [], [], [], [], [], ["quarter_4", "seed"],
     "the last quarter holds the seed and comes off with it"),
    ("sliced", "slice_piece", True, [], [], [], [], [],
     [f"half_{s}_slice_{i}" for s in "ab" for i in range(1, 5)], "four clean slices"),
    ("sliced_partly_mashed", "slice_piece", False, ["mesocarp"], [], ["ripeness_stage"], [],
     ["mash_stage", "mash_width", "mash_thickness_slope", "mash_loss_fraction"], [], "some slices mashed: flesh too soft"),
    ("mashed", "slice_piece", False, ["mesocarp"], [], ["ripeness_stage"], [],
     ["mash_stage", "mash_width", "mash_thickness_slope", "mash_loss_fraction"], [], "half or more of the slices mashed"),
    ("slice_stalled", "slice_piece", False, [], [], ["ripeness_stage", "skin_toughness"], [], [], [],
     "a stroke stalls at the force limit: the slices on either side stay joined"),
    ("seed_in_piece", "slice_piece", False, [], [], [], [], [], [], "the blade meets the seed: pit the piece first"),
    ("peeled", "peel_skin", True, [], [], [], [], [], [f"quarter_{i}_peeled" for i in range(1, 5)],
     "no skin left, at most 5 % of the flesh lost"),
    ("peel_torn", "peel_skin", False, ["flesh_outer"], ["exocarp"], ["ripeness_stage"], ["peel_skin"],
     ["peel_flesh_stage", "peel_flesh_width", "peel_flesh_floor", "tear_persist", "low_angle_factor", "tear_depth_mm"], [],
     "flesh comes away with the skin (overripe flesh is weaker than its bond to the skin)"),
    ("skin_left", "peel_skin", False, [], ["flesh_outer"], ["ripeness_stage"], [],
     ["peel_release_stage", "peel_release_width", "peel_patch_fraction"], [],
     "the skin strip breaks and leaves a patch on the flesh (unripe skin does not let go)"),
    ("scooped", "peel_skin", True, [], [], [], [], ["spoon_loss_mm"], [],
     "the feedback's last resort: the flesh is scooped out of the skin with the spoon"),
]
# the pieces old outcomes leave (the kitchen's pieces after twist and pit)
OLD_OUTCOME_PIECES = {"halved": ["half_a", "half_b_clean"], "halved_torn": ["half_a", "half_b"],
                      "pitted": ["half_a_pitted_clean", "seed"], "pitted_testa_left": ["half_a_pitted", "seed"],
                      "cavity_clean": ["half_a_pitted_clean"]}
STEP_PIECES = {"twist_apart": ["half_a", "half_b", "half_b_clean"], "remove_seed": ["half_a_pitted", "half_a_pitted_clean", "seed"],
               "peel_seed_coat": ["half_a_pitted_clean"], "quarter_cut": [f"quarter_{i}" for i in range(1, 5)],
               "lift_quarter": [f"quarter_{i}" for i in range(1, 5)] + ["seed"],
               "slice_piece": [f"half_{s}_slice_{i}" for s in "ab" for i in range(1, 5)],
               "peel_skin": [f"quarter_{i}_peeled" for i in range(1, 5)]}
WORKED_AROUND = {"halved_torn": "route_recover_slices", "stuck_twist": "route_recover_quarters"}

# the kitchen's pieces (cram/meshes/avocado_4/manifest.json) as individuals: kitchen name -> (individual, class, cut from)
PIECE_IND = {"whole": "whole_fruit", "seed": "loose_seed"}
PIECE_CLASS = [(r"^whole$", "WholePiece"), (r"_slice_\d$", "Slice"), (r"^half_[ab]", "Half"),   # first match wins
               (r"^quarter_\d_peeled$", "PeeledQuarter"), (r"^quarter_\d$", "Quarter"), (r"^seed$", "LooseSeed")]
PIECE_DOC = {"whole": "the uncut fruit", "half_a": "the half that holds the seed", "half_b": "the torn half: flesh stayed "
             "on the seed", "half_b_clean": "the half without the seed, cleanly parted",
             "half_a_pitted": "the pitted half with seed-coat sheets left in the cavity",
             "half_a_pitted_clean": "the pitted half, cavity clean", "seed": "the seed in its coat, out of the fruit"}
PIECE_PARTS = {"skin": "exocarp", "flesh_outer": "flesh_outer", "flesh_middle": "flesh_middle",
               "flesh_inner": "flesh_inner", "endocarp": "endocarp", "seed_coat": "seed_coat"}

ROUTES = [   # (route, served as, comment, [(step, via outcome, state)])
    ("route_halve", "halves", "Ripe enough to halve: cut round the seed, twist apart, remove the seed, lift seed-coat "
     "sheets left in the cavity.",
     [("squeeze_test", "stiffness_read", "state_whole"), ("cut_round_seed", "scored", "state_scored"),
      ("twist_apart", "halved", "state_halved"), ("remove_seed", "pitted_testa_left", "state_pitted"),
      ("peel_seed_coat", "cavity_clean", "state_halves_served")]),
    ("route_quarter", "quarters, peeled", "Quartering from the start (a gentle grip cannot twist the halves apart, or "
     "the fruit is softer than any handled): two cuts round the seed, lift the quarters off, peel them.",
     [("squeeze_test", "stiffness_read", "state_whole"), ("cut_round_seed", "scored", "state_scored"),
      ("quarter_cut", "quartered", "state_quartered"), ("lift_quarter", "seed_in_quarter", "state_quarters_lifted"),
      ("peel_skin", "peeled", "state_quarters_peeled")]),
    ("route_recover_slices", "slices", "The halves tore: same breakfast, other means. Pit, then cut the torn halves "
     "into slices and peel them.",
     [("squeeze_test", "stiffness_read", "state_whole"), ("cut_round_seed", "scored", "state_scored"),
      ("twist_apart", "halved_torn", "state_halved_torn"), ("remove_seed", "pitted_testa_left", "state_pitted_torn"),
      ("slice_piece", "sliced", "state_sliced"), ("peel_skin", "peeled", "state_slices_peeled")]),
    ("route_recover_quarters", "quarters", "The halves did not twist apart under a bruise-safe grip: cut once more, "
     "across, lift the quarters off (each needs a quarter of the twist), peel them.",
     [("squeeze_test", "stiffness_read", "state_whole"), ("cut_round_seed", "scored", "state_scored"),
      ("twist_apart", "stuck_twist", "state_scored"), ("quarter_cut", "quartered", "state_quartered"),
      ("lift_quarter", "seed_in_quarter", "state_quarters_lifted"), ("peel_skin", "peeled", "state_quarters_peeled")]),
    ("route_decline", "nothing (kept whole)", "Outside the margin even after waiting: the fruit stays whole.",
     [("squeeze_test", "stiffness_read", "state_whole")]),
]
Q = [f"quarter_{i}" for i in range(1, 5)]
STATES = {   # state -> (pieces, comment)
    "state_whole": (["whole"], "the whole fruit"), "state_scored": (["whole"], "cut round the seed, still in one piece"),
    "state_halved": (["half_a", "half_b_clean"], "two halves, the seed in one"),
    "state_halved_torn": (["half_a", "half_b"], "two halves, flesh torn and left on the seed"),
    "state_pitted": (["half_a_pitted", "half_b_clean", "seed"], "pitted; seed-coat sheets in the cavity"),
    "state_pitted_torn": (["half_a_pitted", "half_b", "seed"], "pitted, one half torn"),
    "state_halves_served": (["half_a_pitted_clean", "half_b_clean", "seed"], "two clean halves in their skin"),
    "state_quartered": (Q + ["seed"], "four quarters on the seed"),
    "state_quarters_lifted": (Q + ["seed"], "four quarters off the seed, the seed aside"),
    "state_quarters_peeled": ([q + "_peeled" for q in Q] + ["seed"], "four peeled quarters"),
    "state_sliced": ([f"half_{s}_slice_{i}" for s in "ab" for i in range(1, 5)] + ["seed"], "eight slices in their skin"),
    "state_slices_peeled": ([f"half_{s}_slice_{i}" for s in "ab" for i in range(1, 5)] + ["seed"],
                            "eight slices, peeled in the process model; the kitchen still shows them in their skin "
                            "(no peeled-slice meshes yet)"),
}
REPLACEMENTS = [   # (replacing, replaced, reason, rests on)
    ("quarter_cut", "twist_apart", "the second cut opens the fruit instead of a twist: a twist needs a torque a "
     "bruise-safe grip may not transmit, and very soft halves smear", ["quarter_interface_fraction"]),
    ("lift_quarter", "twist_apart", "a quarter rolled off the seed from its cut edge needs about a quarter of the "
     "twist's interface torque (half the contact, failing at a peel front)",
     ["quarter_interface_fraction", "quarter_peel_front_factor", "quarter_clean_shift"]),
    ("lift_quarter", "remove_seed", "the seed stays on the last quarter and comes off with it: no spoon in the cavity",
     []),
    ("peel_skin", "scoop", "the quarters are peeled instead of scooped out of the skin; the spoon finishes a piece only "
     "when the feedback sees flesh coming away twice", ["low_angle_factor", "tear_persist"]),
]
# VIGNETTE_PARAMS key -> (the part it is about, the step that uses it)
LAW_OF = [(r"^quarter_|^chunk_", "endocarp", "lift_quarter"), (r"^mash_|^slice_", "mesocarp", "slice_piece"),
          (r"^peel_release|^peel_patch|^piece_skin|^peel_segments", "exocarp", "peel_skin"),
          (r"^peel_flesh|^tear_|^low_angle|^spoon_loss|^peel_ok", "flesh_outer", "peel_skin")]

# end effectors: food/end_effector.py INSTRUMENTS key -> (individual, class); the changer has no INSTRUMENTS row
EE_IND = {"thumb": ("thumb", "ThumbAnchor"), "pr2_gripper": ("pr2_gripper", "PR2Gripper"), "probe": ("probe", "ForceProbe"),
          "probe_tip": ("probe_tip", "ForceProbe"), "gripper_module": ("gripper_module", "ParallelGripperModule"),
          "finray": ("finray", "FinRayGripper"), "hand": ("hand", "DexterousHand"), "changer": ("tool_changer", "ToolChanger")}
EE_DOC = {"thumb": "the human thumb press: the register's bruise threshold (bruise_force_ratio x penetrometer force)",
          "pr2_gripper": "the PR2's gripper: rigid pads, fingertip pressure arrays",
          "probe": "the redesigned squeeze probe: a 30 mm disc with a silicone pad on a load cell (tool changer)",
          "probe_tip": "the first probe: a hemispherical 8 mm tip; it cannot press bruise-safely (Hertz contact)",
          "gripper_module": "a parallel gripper (Franka Hand) on a tool plate, for twisting the halves apart",
          "finray": "Fin Ray soft fingers on the Franka Hand: they spread the pressure (+40 % contact area)",
          "hand": "a Fourier 6-DoF five-finger hand: no force sensor, force from motor current",
          "changer": "a rigid tool coupling for knife, spoon, probe and gripper module"}
# parameters an INSTRUMENTS row does not name, and who they belong to (food/end_effector.py bruise_force, tool_capacity)
EE_EXTRA = {"finger_area_c_mm2": ["thumb", "probe", "hand"], "finger_area_b": ["thumb", "probe", "hand"],
            "finger_area_max_mm2": ["thumb", "hand"], "finray_pressure_reduction": ["finray"],
            "pr2_position_sd_mm": ["pr2_gripper"], "mu_handle_pad": ["pr2_gripper", "gripper_module", "finray", "hand"],
            "hand_tool_contacts": ["hand"], "fr3_position_sd_mm": ["probe", "probe_tip"]}
# DESIGNS roles -> the steps they do (cram/avocado_kitchen.py: squeeze -> do_squeeze; hold and twist -> twist_limit,
# whose cap also bounds the quarter lifts; knife -> the cuts; spoon -> remove_seed, the seed-coat pass, the peel's finish)
ROLE_STEPS = {"squeeze": ["squeeze_test"], "hold": ["twist_apart", "lift_quarter"], "twist": ["twist_apart", "lift_quarter"],
              "knife": ["cut_round_seed", "quarter_cut", "slice_piece"],
              "spoon": ["remove_seed", "peel_seed_coat", "peel_skin"]}
ROLE_PROP = {"squeeze": "squeezesWith", "hold": "holdsWith", "twist": "twistsWith", "knife": "holdsKnifeWith",
             "spoon": "holdsSpoonWith"}
DESIGN_DOC = {"pr2": "the PR2 lab: its grippers do everything, the knife and the spoon are grasped",
              "hybrid": "GARMI, left Fin Ray soft gripper, right tool changer (probe, knife, spoon, gripper module)",
              "toolchanger": "GARMI, tool changers on both arms (left couples a Fin Ray module)",
              "hands": "GARMI with two dexterous five-finger hands; knife and spoon grasped like by a person"}
STAGES = {2: "firm (stage 2 of 5)", 3: "firm-ripe (stage 3, the lab's instance is 2.96)", 4: "ripe (stage 4)",
          5: "very ripe (stage 5)"}
VERDICTS = ["SHOWN", "PARTLY", "NOT_REACHED"]
SCENE_PIECES = {"S2": ["whole"], "S3": ["whole"], "S4": ["whole"], "S5": ["half_a", "half_b_clean"] + Q,
                "S6": ["half_a", "half_b"], "S7": [f"half_{s}_slice_{i}" for s in "ab" for i in range(1, 5)] + Q,
                "S8": ["half_a_pitted", "half_a_pitted_clean", "seed"], "S9": [q + "_peeled" for q in Q],
                "S10": ["half_a_pitted_clean", "half_b_clean"] + [q + "_peeled" for q in Q]}
SCENE_STEPS = {"S2": ["squeeze_test"], "S5": ["cut_round_seed", "twist_apart", "quarter_cut", "lift_quarter"],
               "S6": ["twist_apart"], "S7": ["slice_piece", "quarter_cut", "lift_quarter"],
               "S8": ["remove_seed", "peel_seed_coat"], "S9": ["peel_skin"]}
NOT_A_SIMPLIFICATION = re.compile(r"^(declined|not needed|no twist)")   # a run that did not reach the scene's behaviour
ROUTE_OF = {"halve": "route_halve", "quarter": "route_quarter", None: "route_decline"}


def piece_ind(name: str) -> str:
    return PIECE_IND.get(name, name)


def piece_class(name: str) -> str:
    return next(c for pat, c in PIECE_CLASS if re.search(pat, name))


def manifest() -> dict | None:
    return json.loads(MESHES.read_text()) if MESHES.exists() else None


# ---------------------------------------------------------------------------------------------------- A-box
def add_abox(A, INST, AVO, avo_model, statuses: set):
    """Add the preparation's individuals to the A-box (before build_kb asserts the inverses and the closure)."""
    from food import end_effector as EE
    from food import avocado_vignette as V
    from food.avocado import flesh_E_MPa, penetrometer_force

    def lit(v, dt=None):
        return Literal(v, datatype=dt) if dt else Literal(v)

    def ind(name, cls, label=None, comment=None):
        s = INST[name]
        A.add((s, RDF.type, AVO[cls]))
        A.add((s, RDFS.label, Literal(label or name.replace("_", " "))))
        if comment:
            A.add((s, RDFS.comment, Literal(comment)))
        return s

    def status(s):
        key = "status_" + s.replace("-", "_").replace(" ", "_")
        if key not in statuses:
            A.add((AVO[key], RDF.type, AVO.EvidenceStatus))
            statuses.add(key)
        return AVO[key]

    # ---- steps, measurements, outcomes
    for name, cls, comment in NEW_STEPS:
        ind(name, cls, comment=comment)
    for step, ps in NEW_ACTS_ON.items():
        for p in ps:
            A.add((INST[step], AVO.actsOn, INST[p]))
    for step, ps in NEW_STOPS_ON.items():
        for p in ps:
            A.add((INST[step], AVO.stopsOn, INST[p])), A.add((INST[step], AVO.actsOn, INST[p]))
    for step, tools in NEW_USES.items():
        for t in tools:
            A.add((INST[step], AVO.usesInstrument, INST[t]))
    for m, step, about, comment in NEW_MEASUREMENTS:
        if about is not None:
            A.add((INST[m], RDF.type, AVO.Measurement)), A.add((INST[m], RDFS.comment, Literal(comment)))
            for h in about:
                A.add((INST[m], AVO.informsAbout, INST[h]))
        A.add((INST[step], AVO.measures, INST[m]))
    for o, step, nominal, dmg, leaves, fav, rec, rests, pieces, comment in NEW_OUTCOMES:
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
        for k in rests:
            A.add((INST[o], AVO.outcomeRestsOn, INST["law_" + k]))
        for pc in pieces:
            A.add((INST[o], AVO.leavesPiece, INST[piece_ind(pc)]))
    for o, pieces in OLD_OUTCOME_PIECES.items():
        for pc in pieces:
            A.add((INST[o], AVO.leavesPiece, INST[piece_ind(pc)]))
    for o, route in WORKED_AROUND.items():
        A.add((INST[o], AVO.isWorkedAroundBy, INST[route]))
    for step, pieces in STEP_PIECES.items():
        for pc in pieces:
            A.add((INST[step], AVO.producesPiece, INST[piece_ind(pc)]))

    # ---- the law constants of the new steps
    for key, (val, unit, st, note) in V.VIGNETTE_PARAMS.items():
        e = ind("law_" + key, "ProcessLawParameter", label=key, comment=note)
        A.add((e, AVO.unit, Literal(unit))), A.add((e, AVO.registerValue, Literal(str(val))))
        A.add((e, AVO.registerSource, Literal("food/avocado_vignette.py"))), A.add((e, AVO.hasEvidenceStatus, status(st)))
        part, step = next((p, s) for pat, p, s in LAW_OF if re.search(pat, key))
        A.add((e, AVO.aboutPart, INST[part])), A.add((e, AVO.usedByStep, INST[step]))

    # ---- pieces and their tissues
    man = manifest()
    pieces = {}
    if man:
        for name, rec in man["pieces"].items():
            if name == "lemon":
                continue
            pieces[name] = [p["part"] for p in rec["parts"]]
    for name, tissues in pieces.items():
        pi = piece_ind(name)
        doc = PIECE_DOC.get(name) or (
            f"{name.replace('_', ' ')}: cut from {man['pieces'][name].get('derived_from', 'the whole fruit').replace('_', ' ')}"
            + (", without its skin" if man["pieces"][name].get("peeled") else ""))
        s = ind(pi, piece_class(name), label=name.replace("_", " "), comment=doc)
        for part in tissues:
            t = ind(f"{pi}_{part}", "PieceTissue", label=f"{name.replace('_', ' ')}: {part.replace('_', ' ')}")
            A.add((s, AVO.hasPieceTissue, t)), A.add((t, AVO.ofTissue, INST[PIECE_PARTS[part]]))
            A.add((s, AVO.pieceContains, INST[PIECE_PARTS[part]]))
            A.add((t, AVO.pieceMesh, Literal(f"{name}/{part}"))), A.add((t, AVO.pieceBody, Literal(f"avocado_{name}_{part}")))
            A.add((t, AVO.sceneBody, Literal(f"avocado_{name}_{part}"))), A.add((s, AVO.sceneBody, Literal(f"avocado_{name}_{part}")))
        src = man["pieces"][name].get("derived_from")
        if src and src in pieces and src != name:
            A.add((s, AVO.cutFrom, INST[piece_ind(src)]))
    for q in Q:
        if q in pieces and q + "_peeled" in pieces:
            A.add((INST[q], AVO.peeledInto, INST[q + "_peeled"]))
    for name in ("half_a", "half_b", "half_b_clean"):
        if name in pieces:
            A.add((INST[name], AVO.cutFrom, INST["whole_fruit"]))
    for name in ("half_a_pitted", "half_a_pitted_clean"):
        if name in pieces:
            A.add((INST[name], AVO.cutFrom, INST["half_a"]))

    # ---- routes, route steps, states
    for st, (pcs, comment) in STATES.items():
        s = ind(st, "PreparationState", label=st[len("state_"):].replace("_", " "), comment=comment)
        for pc in pcs:
            if pc in pieces:
                A.add((s, AVO.hasPiece, INST[piece_ind(pc)]))
    for route, served, comment, steps in ROUTES:
        r = ind(route, "PreparationRoute", label=route[len("route_"):].replace("_", " "), comment=comment)
        A.add((r, AVO.servedAs, Literal(served)))
        for i, (step, via, state) in enumerate(steps, 1):
            x = ind(f"{route}_{i}", "RouteStep", label=f"{route[len('route_'):].replace('_', ' ')} {i}: {step.replace('_', ' ')}")
            A.add((r, AVO.hasRouteStep, x)), A.add((x, AVO.ofStep, INST[step])), A.add((x, AVO.viaOutcome, INST[via]))
            A.add((x, AVO.routePosition, Literal(i, datatype=XSD.integer))), A.add((x, AVO.resultsIn, INST[state]))
            A.add((INST[step], AVO.onRoute, r))
        A.add((r, AVO.hasFinalState, INST[steps[-1][2]]))
    for j, (new, old, why, rests) in enumerate(REPLACEMENTS, 1):
        x = ind(f"replacement_{j}", "StepReplacement", label=f"{new.replace('_', ' ')} for {old.replace('_', ' ')}",
                comment=why)
        A.add((x, AVO.replacingStep, INST[new])), A.add((x, AVO.replacedStep, INST[old]))
        A.add((x, AVO.replacementReason, Literal(why))), A.add((INST[new], AVO.replacesStep, INST[old]))
        for k in rests:
            A.add((x, AVO.replacementRestsOn, INST["law_" + k]))

    # ---- end effectors, designs, the parameter table and its sources
    cands = json.loads((ROOT / "knowledge/mined/end_effector_candidates.json").read_text())["candidates"]
    reviews = json.loads((ROOT / "knowledge/mined/reviews.json").read_text())
    for c in cands:
        s = ind("src_" + c["id"], "SourceCandidate", label=c["id"], comment=c["claim"])
        A.add((s, AVO.citation, Literal(c["source"]["citation"]))), A.add((s, AVO.sourceKind, Literal(c["source"].get("kind") or "")))
        rv = reviews.get(c["id"])
        if rv:
            A.add((s, AVO.reviewDecision, Literal(rv["decision"]))), A.add((s, AVO.reviewNote, Literal(rv.get("note") or "")))
    known = {c["id"] for c in cands}
    for key, (ei, cls) in EE_IND.items():
        e = ind(ei, cls, label=ei.replace("_", " "), comment=EE_DOC[key])
        spec = EE.INSTRUMENTS.get(key, {})
        if "contacts" in spec:
            A.add((e, AVO.contacts, Literal(int(spec["contacts"]), datatype=XSD.integer)))
        if "grip_min" in spec:
            A.add((e, AVO.minGripN, Literal(float(EE.END_EFFECTOR[spec["grip_min"]][0]), datatype=XSD.double)))
            A.add((e, AVO.maxGripN, Literal(float(EE.END_EFFECTOR[spec["grip"]][0]), datatype=XSD.double)))
    for k in ("left_gripper", "right_gripper"):
        A.add((INST["pr2_gripper"], AVO.isModelOf, INST[k]))
    owners = {}
    for key, spec in EE.INSTRUMENTS.items():
        for v in spec.values():
            if isinstance(v, str) and v in EE.END_EFFECTOR:
                owners.setdefault(v, set()).add(key)
    for k, who in EE_EXTRA.items():
        owners.setdefault(k, set()).update(who)
    for key, (val, unit, st, src, note) in EE.END_EFFECTOR.items():
        e = ind("ee_" + key, "EndEffectorParameter", label=key, comment=note or None)
        A.add((e, AVO.unit, Literal(unit))), A.add((e, AVO.registerValue, Literal(str(val))))
        A.add((e, AVO.registerSource, Literal(src))), A.add((e, AVO.hasEvidenceStatus, status(st)))
        for inst_key in sorted(owners.get(key, ())):
            A.add((e, AVO.aboutInstrument, INST[EE_IND[inst_key][0]]))
        for sid in re.split(r"[,\s]+", src):
            if sid in known:
                A.add((e, AVO.restsOnSource, INST["src_" + sid]))
    for design, roles in EE.DESIGNS.items():
        d = ind("design_" + design, "RobotDesign", label=design, comment=DESIGN_DOC.get(design))
        for role, inst_key in roles.items():
            e = INST[EE_IND[inst_key][0]]
            A.add((d, AVO[ROLE_PROP[role]], e))
            for step in ROLE_STEPS[role]:
                A.add((e, AVO.servesStep, INST[step]))

    # ---- bruise forces (DERIVED at build time: bruise_force over the instance's diameter at four stages)
    D_mm = avo_model.D * 1e3
    derived = status("DERIVED")
    for sv, label in STAGES.items():
        s = ind(f"stage_{sv}", "RipenessStage", label=f"stage {sv}", comment=label)
        A.add((s, AVO.stageValue, Literal(float(sv), datatype=XSD.double)))
        A.add((s, AVO.penetrometerN, Literal(round(float(penetrometer_force(sv)), 2), datatype=XSD.double)))
        for key in EE.INSTRUMENTS:
            F = float(EE.bruise_force(penetrometer_force(sv), flesh_E_MPa(sv), D_mm, key))
            b = ind(f"bruise_{key}_s{sv}", "BruiseLimit", label=f"{key.replace('_', ' ')} at stage {sv}",
                    comment=f"bruise_force(penetrometer {penetrometer_force(sv):.1f} N, E {flesh_E_MPa(sv):.3f} MPa, "
                            f"D {D_mm:.1f} mm, '{key}')")
            A.add((b, AVO.ofInstrument, INST[EE_IND[key][0]])), A.add((b, AVO.atStage, s))
            A.add((b, AVO.bruiseForceN, Literal(round(F, 3), datatype=XSD.double)))
            A.add((b, AVO.bruisesTissue, INST["mesocarp"])), A.add((b, AVO.valueStatus, derived))

    # ---- the scenario's findings (data/vignette_verdicts.json)
    vd = json.loads((ROOT / "data/vignette_verdicts.json").read_text())
    for v in VERDICTS:
        A.add((AVO["verdict_" + v], RDF.type, AVO.Verdict)), A.add((AVO["verdict_" + v], RDFS.label, Literal(v.replace("_", " "))))
    sim = status("SIMULATION")
    for sid, sc in vd["scenes"].items():
        f = ind("finding_" + sid, "SceneFinding", label=f"{sid} {sc['title']}",
                comment=f"{sc['title']}: best verdict {sc['verdict']} in {len(sc['runs'])} of {len(vd['runs'])} runs")
        A.add((f, AVO.findingIndex, Literal(int(sid[1:]), datatype=XSD.integer)))
        A.add((f, AVO.sceneTitle, Literal(sc["title"]))), A.add((f, AVO.valueStatus, sim))
        A.add((f, AVO.hasBestVerdict, AVO["verdict_" + sc["verdict"].replace(" ", "_")]))
        A.add((f, AVO.runsAtBest, Literal(len(sc["runs"]), datatype=XSD.integer)))
        A.add((f, AVO.runsTotal, Literal(len(vd["runs"]), datatype=XSD.integer)))
        notes = simplifications(sc.get("notes", {}))
        for j, (txt, runs) in enumerate(sorted(notes.items()), 1):
            x = ind(f"simplification_{sid}_{j}", "Simplification", label=f"{sid}: {txt[:60]}", comment=txt)
            A.add((f, AVO.hasSimplification, x)), A.add((x, AVO.simplificationText, Literal(txt)))
            A.add((x, AVO.simplificationRuns, Literal(len(runs), datatype=XSD.integer)))
        for pc in SCENE_PIECES.get(sid, []):
            if pc in pieces:
                A.add((f, AVO.sceneShowsPiece, INST[piece_ind(pc)]))
        for st in SCENE_STEPS.get(sid, []):
            A.add((f, AVO.sceneInvolvesStep, INST[st]))

    # ---- the benchmark (scoreboard: SIMULATION; misses: DERIVED from the held-out records)
    board = json.loads((ROOT / "data/benchmark/scoreboard.json").read_text())["board"]
    for key, b in board.items():
        design = key.split("/", 1)[1]
        rows = heldout(key)
        bm = ind("bench_" + design, "DesignBenchmark", label=f"{design} on the held-out fruits",
                 comment=f"{design}: {b['fruits']} held-out fruits; routes: " + ", ".join(
                     f"{'decline' if r == 'None' else r} {n}" for r, n in b["routes"].items())
                 + f"; {b['bruised']} bruised (SIMULATION, decision mode: motions not planned)")
        A.add((bm, AVO.benchmarkOf, INST["design_" + design])), A.add((bm, AVO.valueStatus, sim))
        for p, v, dt in (("fruitsScored", b["fruits"], XSD.integer), ("bruisedFruits", b["bruised"], XSD.integer),
                         ("beliefSdAtExam", b["belief_sd_exam"], XSD.double),
                         ("missesNearMargin", b["s3_misses_near_margin"], XSD.integer)):
            A.add((bm, AVO[p], Literal(v, datatype=dt)))
        for sid, s in b["scenes"].items():
            x = ind(f"score_{design}_{sid}", "SceneScore", label=f"{design} {sid}")
            A.add((bm, AVO.hasSceneScore, x)), A.add((x, AVO.scoreForScene, INST["finding_" + sid]))
            A.add((x, AVO.passRate, Literal(float(s["pass_rate"]), datatype=XSD.double)))
            A.add((x, AVO.trials, Literal(int(s["n"]), datatype=XSD.integer))), A.add((x, AVO.valueStatus, sim))
        for rname, n in b["routes"].items():
            route = ROUTE_OF[None if rname == "None" else rname]
            x = ind(f"tally_{design}_{route[len('route_'):]}", "RouteTally", label=f"{design}: {route[len('route_'):]}")
            A.add((bm, AVO.hasRouteTally, x)), A.add((x, AVO.tallyRoute, INST[route]))
            A.add((x, AVO.tallyCount, Literal(int(n), datatype=XSD.integer))), A.add((x, AVO.valueStatus, sim))
        if rows:
            summ, misses = misses_of(rows, design)
            for p, v in summ.items():
                A.add((bm, AVO[p], Literal(round(v, 3), datatype=XSD.double)))
            for j, m in enumerate(misses, 1):
                x = ind(f"miss_{design}_{m['scene']}_{j}", "DecisionMiss", label=f"{design} {m['scene']}: {m['text'][:50]}",
                        comment=m["text"])
                A.add((bm, AVO.hasDecisionMiss, x)), A.add((x, AVO.missInScene, INST["finding_" + m["scene"]]))
                A.add((x, AVO.missCount, Literal(m["count"], datatype=XSD.integer))), A.add((x, AVO.missUnit, Literal(m["unit"])))
                A.add((x, AVO.missText, Literal(m["text"]))), A.add((x, AVO.missWhy, Literal(m["why"])))
                A.add((x, AVO.valueStatus, derived))
                if "chose" in m:
                    A.add((x, AVO.missChoseRoute, INST[ROUTE_OF[m["chose"]]]))
                    A.add((x, AVO.missRuleRoute, INST[ROUTE_OF[m["rule"]]]))
                for k in m["depends"]:
                    A.add((x, AVO.missDependsOn, INST[k]))
    return dict(pieces=len(pieces), piece_tissues=sum(len(t) for t in pieces.values()),
                end_effector_parameters=len(EE.END_EFFECTOR), law_parameters=len(V.VIGNETTE_PARAMS),
                sources=len(cands), scenes=len(vd["scenes"]), designs_benchmarked=len(board))


def simplifications(notes: dict) -> dict:
    """{text: runs}: the runs' notes, a note that repeats a shorter one split into that one and the rest (a run's note
    is its marks joined by '; '); notes that say the run did not reach the behaviour (declined, not needed) left out"""
    texts = sorted(set(notes.values()), key=len)
    parts = {}
    for t in texts:
        rest = t
        for k in [x for x in texts if len(x) < len(t) and x in t]:
            rest = rest.replace(k, "")
        own = [x for x in texts if len(x) < len(t) and x in t]
        rest = "; ".join(p for p in (q.strip() for q in rest.split(";")) if p)
        parts[t] = own + ([rest] if rest else [])
    out = {}
    for run, t in notes.items():
        for p in parts[t]:
            for q in parts.get(p, [p]) if p != t else [p]:
                if not NOT_A_SIMPLIFICATION.match(q):
                    out.setdefault(q, set()).add(run)
    return out


def heldout(board_key: str) -> list[dict]:
    d = ROOT / "data/benchmark" / board_key
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json")) if p.stem.isdigit()] if d.is_dir() else []


def _bench():
    sys.path.insert(0, str(ROOT / "cram"))
    import vignette_bench   # noqa: E402  (cram/: the scoreboard's own scoring; imports only numpy at the top)
    return vignette_bench


def misses_of(rows: list[dict], design: str):
    """The design's summary (belief range against the true stage) and its misses, grouped by what went wrong, with
    the scoreboard's scoring (cram/vignette_bench.py score_fruit). A miss of a belief-driven scene (S2, S3, S4) depends
    on the squeeze reading's error model of the design's squeeze instrument (food/end_effector.py squeeze_rel_sd:
    sigma_F, sigma_d); a peel miss (S9) on the peel laws (food/avocado_vignette.py, ILLUSTRATIVE)."""
    from food import end_effector as EE
    import numpy as np
    vb = _bench()
    ok = [r for r in rows if "error" not in r]
    exam = np.array([r["truth"]["stage_at_exam"] or r["truth"]["stage"] for r in ok])
    mean = np.array([r["belief"]["stage_mean"] for r in ok])
    decided = np.array([r["truth"]["stage_at_decision"] or r["truth"]["stage"] for r in ok])
    summ = dict(beliefMeanLow=float(mean.min()), beliefMeanHigh=float(mean.max()), examStageLow=float(exam.min()),
                examStageHigh=float(exam.max()),
                twistCapNm=float(np.mean([r["decision_limits"]["twist"] for r in ok if r.get("decision_limits")])))
    sq = EE.INSTRUMENTS[EE.DESIGNS[design]["squeeze"]]
    sense = ["ee_" + sq[k] for k in ("sigma_F", "sigma_d") if k in sq]
    belief = (f"after the squeeze ({EE.DESIGNS[design]['squeeze'].replace('_', ' ')}) the belief's mean stayed within "
              f"{summ['beliefMeanLow']:.2f}-{summ['beliefMeanHigh']:.2f} while the true stage at the exam ran "
              f"{summ['examStageLow']:.2f}-{summ['examStageHigh']:.2f}")
    peel_laws = ["law_" + k for k in ("peel_release_stage", "peel_flesh_stage", "tear_depth_mm", "peel_ok_loss_fraction")]
    groups = {}

    def add(scene, text, unit, why, depends, n=1, **extra):
        g = groups.setdefault((scene, text), dict(scene=scene, text=text, unit=unit, why=why, depends=depends, count=0,
                                                  **extra))
        g["count"] += n

    for r in ok:
        sc = vb.score_fruit(r)
        T, B = r["truth"], r["belief"]
        if sc.get("S2") is False:
            inside = B["stage_q05"] <= (T["stage_at_exam"] or T["stage"]) <= B["stage_q95"]
            add("S2", "the squeeze bruised the fruit" if inside else "the true stage lay outside the belief's 90 % interval",
                "fruits", belief, sense)
        if sc.get("S3") is False:
            name = {"halve": "halve", "quarter": "quarter", None: "decline"}
            add("S3", f"chose to {name[r['route']]} where the rule on the true fruit says {name[T['rule_route']]}",
                "fruits", belief, sense, chose=r["route"], rule=T["rule_route"],
                near=0)
            groups[("S3", f"chose to {name[r['route']]} where the rule on the true fruit says {name[T['rule_route']]}")][
                "near"] += vb.margin_distance(T) < 0.1
        if sc.get("S4") is False:
            add("S4", "did not say it is softer than any handled, though it was" if not r["novel"]["flagged"]
                else "said it is softer than any handled, though it was not", "fruits", belief, sense)
        for sid in ("S6", "S8", "S10"):
            if sc.get(sid) is False:
                add(sid, f"failed the scene's criterion ({sid})", "fruits", "see cram/vignette_bench.py", [])
        if T.get("peel_n") and T["peel_ok"] < T["peel_n"]:
            add("S9", "a peeled piece kept skin or lost more than 5 % of its flesh", "pieces",
                f"peel laws ILLUSTRATIVE (skin strips break below stage ~3, flesh comes away above ~4.7); when the "
                f"fruits were cut their true stages ran {decided.min():.2f}-{decided.max():.2f}", peel_laws,
                n=T["peel_n"] - T["peel_ok"])
    for g in groups.values():
        if g["scene"] == "S3":
            g["why"] += f"; near the decision margin (within 0.1): {g['near']} of these {g['count']} fruits"
    for g in groups.values():
        if g["count"] == 1:
            g["unit"] = g["unit"][:-1]
    return summ, sorted(groups.values(), key=lambda g: (int(g["scene"][1:]), -g["count"]))


# ---------------------------------------------------------------------------------------------------- closure
def add_closure(A, complete, INST, AVO):
    """Declared complete: the new steps' relations, every step's routes, the new outcomes' repairs, the pieces' tissues,
    the scenes' best verdict."""
    steps = [s for c in ("SqueezeTest", "CutRoundSeed", "TwistApart", "RemoveSeed", "PeelSeedCoat", "Scoop", "QuarterCut",
                         "LiftQuarter", "SliceInSkin", "PeelSkin") for s in A.subjects(RDF.type, AVO[c])]
    for s in dict.fromkeys(steps):
        complete(s, AVO.onRoute, list(A.objects(s, AVO.onRoute)))
    for name, *_ in NEW_STEPS:
        s = INST[name]
        complete(s, AVO.actsOn, list(A.objects(s, AVO.actsOn)))
        complete(s, AVO.hasPossibleOutcome, list(A.objects(s, AVO.hasPossibleOutcome)))
        complete(s, AVO.usesInstrument, list(A.objects(s, AVO.usesInstrument)))
    for o, *_ in NEW_OUTCOMES:
        complete(INST[o], AVO.isRecoveredBy, list(A.objects(INST[o], AVO.isRecoveredBy)))
    for cls in ("WholePiece", "Half", "Quarter", "PeeledQuarter", "Slice", "LooseSeed"):
        for p in A.subjects(RDF.type, AVO[cls]):
            complete(p, AVO.pieceContains, list(A.objects(p, AVO.pieceContains)))
            complete(p, AVO.hasPieceTissue, list(A.objects(p, AVO.hasPieceTissue)))
    for f in A.subjects(RDF.type, AVO.SceneFinding):
        complete(f, AVO.hasBestVerdict, list(A.objects(f, AVO.hasBestVerdict)))
