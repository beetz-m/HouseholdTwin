"""
The scene-arrangement knowledge base: the layouts of the avocado preparation (data/layout_facts.json, written by
cram/layout_facts.py) as an A-box over the CRAM L2 module scene-arrangement
(~/ResearchSpace/foundation/okf/cram/L2-conceptual-framework/ontology/scene-arrangement-dl.md, exported under avo:),
with the module's defined classes in the form krrood classifies, and a declared closure. KnowRob entity queries answer
the competency questions of layout_queries.json over it (run_layout_queries.py).

What comes from where (the KB never recomputes geometry the facts give):
  items, zones, roles, hands, supports, heights     data/layout_facts.json (DESIGN / ILLUSTRATIVE / SOURCED per item)
  reach of each pick point, per arm                  data/layout_facts.json (SIMULATION; left arm: "not measured")
  gaps, sight lines, occluders, height order         data/layout_facts.json (DESIGN footprints; SIMULATION camera)
  board space budget per variant (P11)              data/layout_facts.json (DERIVED)
  the heuristics P1-P16 and their texts              cram/scene_templates.py (docstring)
  the lift setting of the measured camera pose      data/garmi_camera_pose.json ("torso MID")
  the start-posture finding at 0.90 m / MID         workbench scene_principles P13 (REPORTED: not yet in the facts)
  approach observability (P14)                      DERIVED here from the facts' camera and item positions (below)
  capability maps at the layouts' lift              data/capability/perceive_<lift>.json, reach_<arm>_<lift>.json
                                                     (cram/capability_maps.py; SIMULATION; camera resolution and depth
                                                     noise ILLUSTRATIVE): only the voxels that contain an item's top
                                                     centre (nearest grid centre, 0.05 m grid) enter the KB
  which heuristic serves which objective, secures which hard constraint and is assessed by which measure
                                                     our reading of the principles (HEURISTIC_MAP, construction)

Joins the generator makes (lookups, not computations): the reach reading of the hand that uses an element
(usingHandReach) and of the other hand (otherHandReach); an ablation layout's base layout and each element's counterpart
there (same design, same item name); the tool-changer station of a layout's slots (the slots in one zone form one
station, P7); the ablated heuristic of a variant (its name: CT1-noP11 drops P11). Episode checks (no penetration in an
episode, no motion stall) are PENDING: the facts hold no episode record (stage 2 not run).

Approach observability (P14, user 2026-11-29): for an element and an approach direction d (from above (0, 0, -1), from
the front (1, 0, 0), from the right side (0, 1, 0), from the left side (0, -1, 0); x away from the robot, y to its
left) the angle between d and the camera's line of sight to the element's top centre, taken against the line (0-90
deg: closing in towards or away from the camera are both along its depth axis); below 45 deg the hand closes in along
the depth axis (PoorlyObservable). The hand occludes the element during the approach when its
pre-grasp position (HAND_STANDOFF_M back along d from the top centre) lies between camera and element within
HAND_RADIUS_M of the line of sight (both ILLUSTRATIVE). Positions: the facts' footprint centres and top heights; the
camera: the facts' camera_above_counter.

Writes build/layout-tbox.ttl, build/layout-abox.ttl, build/layout-closure.ttl and build/layout_summary.json.

    ~/.virtualenvs/cramera-assist/bin/python avocado_explorer/layout_kb.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, XSD

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"
FACTS = ROOT / "data/layout_facts.json"
TEMPLATES = ROOT / "cram/scene_templates.py"
CAMERA_POSE = ROOT / "data/garmi_camera_pose.json"
FILES = [BUILD / "layout-tbox.ttl", BUILD / "layout-abox.ttl"]
CLOSURE = BUILD / "layout-closure.ttl"
QUERIES = HERE / "layout_queries.json"
MODULE_EXPORT = Path.home() / "ResearchSpace/foundation/okf/cram/L2-conceptual-framework/out/scene-arrangement-tbox.ttl"
AVOCADO_EXPORT = MODULE_EXPORT.with_name("avocado-preparation-tbox.ttl")   # the module the reused classes come from

AVO = Namespace("https://aicor.knowledge/household/avocado#")
LAY = Namespace("https://aicor.knowledge/household/scene/avocado-prep#")
INST = Namespace("https://aicor.knowledge/household/food/avocado_4#")     # the twin's design individuals (prep_kb.py)
DUL = Namespace("http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#")
CRAM = Namespace("http://aicor.knowledge/l2-ontology.owl#")   # CRAM / AICOR classes the module references (union IRIs)
UNION_NAMES = {"EpistemicStatus", "hasEpistemicStatus"}       # AICOR's, not avo: (the module only references them)


def V(name: str) -> URIRef:
    """the IRI of a vocabulary name: avo: (the module's export), or the union IRI for what the module only references"""
    return CRAM[name] if name in UNION_NAMES else AVO[name]

OBSERVABILITY_THRESHOLD_DEG = 45.0     # user, 2026-11-29 ("e.g. 45 deg")
HAND_STANDOFF_M = 0.10                 # ILLUSTRATIVE: pre-grasp distance of the hand from the item's top centre
REACHABILITY_THRESHOLD = 0.25         # ILLUSTRATIVE: a voxel below this reachability index is poorly reachable
CAPABILITY = ROOT / "data/capability"  # cram/capability_maps.py: perceive_<lift>.json, reach_<arm>_<lift>.json
PERCEPTION_TASKS = [  # (individual, class, requirement) - cram/capability_maps.py docstring
    ("task_detect", "DetectTask", "an avocado-sized object (65 mm) spans >= 20 px"),
    ("task_examine", "ExamineTask", "size measurement: depth noise <= 2 mm and <= 2 mm per pixel"),
    ("task_inspect", "InspectTask", "look into a cavity facing up: examine + line of sight <= 45 deg from the vertical")]
HAND_RADIUS_M = 0.05                   # ILLUSTRATIVE: the hand as a sphere (Franka Hand ~0.2 m wide, fingers ~0.1 m)
START_POSTURE_FINDING = dict(          # scene check 2026-11-29 (cram/scene_world.py, data/scenes/*_check.json)
    counter_top=0.90, lift="MID", result="passed",
    label="SIMULATION (scene check 2026-11-29: parked at 0.90 m / MID every robot body is >= 10 cm from the counter; "
          "reach failures came from the planner lowering the lift during a motion until the torso met the 15 mm "
          "counter margin, not from the start posture; the earlier workbench reading was wrong)")
APPROACHES = {"from_above": (0.0, 0.0, -1.0), "from_front": (1.0, 0.0, 0.0), "from_right_side": (0.0, 1.0, 0.0),
              "from_left_side": (0.0, -1.0, 0.0)}

# ---------------------------------------------------------------------------------------------------- T-box
# (class, superclass) - the module's classes the KB uses, under avo: (dul: where the module grounds in dul)
CLASSES = [
    ("WorkSurface", DUL.PhysicalObject), ("Counter", "WorkSurface"), ("CuttingBoard", "WorkSurface"),
    ("LayoutRegion", DUL.SpaceRegion), ("CounterZone", "LayoutRegion"),
    ("WorkPlaceZone", "CounterZone"), ("ToolZone", "CounterZone"), ("StagingZone", "CounterZone"),
    ("SupplyZone", "CounterZone"), ("FreeFrontZone", "CounterZone"),
    ("LeftSideZone", "CounterZone"), ("RightSideZone", "CounterZone"), ("CentreZone", "CounterZone"),
    ("BoardZone", "LayoutRegion"), ("CuttingArea", "BoardZone"), ("ResultStrip", "BoardZone"),
    ("SeedCorner", "BoardZone"), ("SeedPlace", "LayoutRegion"),
    ("Instrument", DUL.PhysicalObject), ("Tool", "Instrument"), ("Knife", "Tool"), ("Spoon", "Tool"),
    ("SqueezeProbe", "Tool"), ("ParallelGripper", "Instrument"), ("FinRayGripper", "Instrument"),
    ("Berry", DUL.PhysicalObject), ("Avocado", "Berry"), ("Lemon", "Berry"), ("FruitHalf", DUL.PhysicalObject),
    ("ServingPlate", DUL.PhysicalObject), ("ToolHolder", DUL.PhysicalObject),
    ("KitchenBowl", DUL.PhysicalObject), ("EggCarton", DUL.PhysicalObject), ("Tomato", "Berry"),
    ("CatchCup", DUL.PhysicalObject), ("BreadRack", DUL.PhysicalObject), ("ButterDish", DUL.PhysicalObject),
    ("IngredientTray", DUL.PhysicalObject), ("CheeseSlices", DUL.PhysicalObject), ("LettuceLeaves", DUL.PhysicalObject),
    ("StrikeSpot", "LayoutRegion"),
    ("ToolChangerStation", DUL.PhysicalObject), ("StationSlot", DUL.PhysicalObject),
    ("SceneTemplate", DUL.Description), ("TemplateVariant", DUL.Description),
    ("AsDesignedVariant", "TemplateVariant"), ("AblationVariant", "TemplateVariant"),
    ("RobotDesign", DUL.Description), ("DesignOverlay", DUL.Description),
    ("SceneLayout", DUL.Description), ("GeneratedLayout", "SceneLayout"), ("LayoutElement", DUL.Entity), ("ItemRole", DUL.Role),
    ("Hand", DUL.PhysicalObject), ("LeftHand", "Hand"), ("RightHand", "Hand"),
    ("HeadCamera", DUL.PhysicalObject), ("WorkingStance", DUL.SpaceRegion),
    ("TorsoLiftSetting", DUL.Region), ("WorkingHeightMode", DUL.Concept),
    ("WorkingHeightConfiguration", DUL.Description),
    ("LayoutOptimisationProblem", DUL.Description), ("LayoutDecisionVariable", DUL.Description),
    ("WorkingHeightVariable", "LayoutDecisionVariable"),
    ("LayoutObjective", DUL.Description), ("RobustnessObjective", "LayoutObjective"),
    ("EffectivenessObjective", "LayoutObjective"), ("EfficiencyObjective", "LayoutObjective"),
    ("FlexibilityObjective", "LayoutObjective"),
    ("HardConstraint", DUL.Description), ("NoPenetrationConstraint", "HardConstraint"),
    ("ReachabilityConstraint", "HardConstraint"), ("VisibilityConstraint", "HardConstraint"),
    ("NoMotionStallConstraint", "HardConstraint"),
    ("PlacementHeuristic", DUL.Description), ("EpistemicStatus", DUL.Concept), ("MeasureKind", DUL.Description),
    ("MeasurementResult", DUL.Region), ("ReachResult", "MeasurementResult"), ("ReachableResult", "ReachResult"),
    ("NotReachableResult", "ReachResult"), ("UnknownReachResult", "ReachResult"),
    ("NotMeasuredReach", "UnknownReachResult"), ("OutsideMeasuredGrid", "UnknownReachResult"),
    ("SightResult", "MeasurementResult"), ("ClearSight", "SightResult"), ("OccludedSight", "SightResult"),
    ("ClearanceResult", "MeasurementResult"), ("ClearOfMargin", "ClearanceResult"),
    ("BelowMarginResult", "ClearanceResult"), ("WithinMarginResult", "BelowMarginResult"),
    ("Interpenetration", "BelowMarginResult"),
    ("BudgetResult", "MeasurementResult"), ("BudgetMet", "BudgetResult"), ("BudgetShort", "BudgetResult"),
    ("ObservabilityResult", "MeasurementResult"), ("WellObservable", "ObservabilityResult"),
    ("PoorlyObservable", "ObservabilityResult"),
    ("CheckResult", "MeasurementResult"), ("CheckPassed", "CheckResult"), ("CheckFailed", "CheckResult"),
    ("CheckPending", "CheckResult"),
    ("LayoutMeasurement", DUL.Description), ("ReachMeasurement", "LayoutMeasurement"),
    ("SightLine", "LayoutMeasurement"), ("ClearanceMeasurement", "LayoutMeasurement"),
    ("HeightOrderInversion", "LayoutMeasurement"), ("BoardBudgetCheck", "LayoutMeasurement"),
    ("EpisodeCheck", "LayoutMeasurement"), ("WorkingHeightReading", "LayoutMeasurement"),
    ("ShoulderHeightReading", "WorkingHeightReading"), ("StartPostureClearanceCheck", "WorkingHeightReading"),
    ("ReachAtWorkHeightReading", "WorkingHeightReading"), ("ManipulabilityReading", "LayoutMeasurement"),
    ("ApproachDirection", DUL.Region), ("ApproachObservation", "LayoutMeasurement"),
    ("WorkVolume", DUL.SpaceRegion), ("CapabilityMap", DUL.Description), ("ReachabilityMap", "CapabilityMap"),
    ("PerceivabilityMap", "CapabilityMap"), ("Voxel", DUL.SpaceRegion),
    ("ReachabilityIndexResult", "MeasurementResult"), ("AdequateReachability", "ReachabilityIndexResult"),
    ("PoorReachability", "ReachabilityIndexResult"),
    ("PerceptionTask", DUL.Task), ("DetectTask", "PerceptionTask"), ("ExamineTask", "PerceptionTask"),
    ("InspectTask", "PerceptionTask"), ("TaskFeasibility", "LayoutMeasurement"),
    ("ConstraintAssessment", DUL.Description), ("ReachAssessment", "ConstraintAssessment"),
    ("VisibilityAssessment", "ConstraintAssessment"), ("PenetrationAssessment", "ConstraintAssessment"),
    ("StallAssessment", "ConstraintAssessment"),
]
# pairwise disjoint sibling sets (krrood decides a membership false by them; the module has them by functional codes)
DISJOINT = [
    ["ReachableResult", "NotReachableResult", "UnknownReachResult"], ["NotMeasuredReach", "OutsideMeasuredGrid"],
    ["ClearSight", "OccludedSight"], ["ClearOfMargin", "BelowMarginResult"], ["WithinMarginResult", "Interpenetration"],
    ["BudgetMet", "BudgetShort"], ["WellObservable", "PoorlyObservable"],
    ["CheckPassed", "CheckFailed", "CheckPending"],
    ["ReachResult", "SightResult", "ClearanceResult", "BudgetResult", "ObservabilityResult", "CheckResult",
     "ReachabilityIndexResult"], ["AdequateReachability", "PoorReachability"],
    ["ReachabilityMap", "PerceivabilityMap"], ["DetectTask", "ExamineTask", "InspectTask"],
    ["LeftHand", "RightHand"], ["LeftSideZone", "RightSideZone", "CentreZone"],
    ["AsDesignedVariant", "AblationVariant"],
    ["ReachAssessment", "VisibilityAssessment", "PenetrationAssessment", "StallAssessment"],
    ["ReachMeasurement", "SightLine", "ClearanceMeasurement", "HeightOrderInversion", "BoardBudgetCheck",
     "EpisodeCheck", "WorkingHeightReading", "ApproachObservation", "TaskFeasibility"],
    ["PlacementHeuristic", "HardConstraint", "LayoutObjective"],
]
OBJECT_PROPERTIES = [  # (property, inverse or None, functional)
    ("hasLayoutElement", "inLayout", False), ("inZone", None, True), ("isZoneOfCounter", None, False),
    ("isZoneOfBoard", None, False), ("liesInBoardZone", None, False), ("playsItemRole", None, True),
    ("usedByHand", None, True), ("restsOn", None, True), ("isHomeOf", None, False),
    ("hasStationSlot", "isSlotOf", False), ("carriesModule", None, True), ("realizesVariant", None, True),
    ("forDesign", None, True), ("variantOf", None, False), ("ablatesHeuristic", "testedByAblation", False),
    ("ablationOf", None, False), ("baseLayout", None, False), ("counterpartInBase", None, False),
    ("overlayFor", None, False), ("overlayOf", None, False), ("requiresModule", None, False),
    ("fromStance", None, False), ("hasHeadCamera", None, False), ("atWorkingHeight", None, False),
    ("atLiftSetting", None, True), ("ofCounter", None, False), ("heightSetBy", None, False),
    ("hasEffectReading", None, False), ("measuredIn", None, False), ("takenAtWorkingHeight", None, False),
    ("hasCheckResult", None, True), ("reachOfElement", None, False), ("reachByHand", None, False),
    ("hasReachResult", None, True), ("usingHandReach", None, True), ("otherHandReach", None, False),
    ("sightTarget", "hasSightLine", False), ("fromCamera", None, False), ("hasSightResult", None, True),
    ("occludedBy", "occludesSightLine", False), ("pairMember", "inClearancePair", False),
    ("pairFirst", None, True), ("pairSecond", None, True), ("hasClearanceResult", None, True),
    ("tallerInner", "isTallerInnerOf", False), ("lowerOuter", "isLowerOuterOf", False),
    ("hasBoardBudget", None, False), ("hasAcrossResult", None, True), ("hasDepthResult", None, True),
    ("hasOrientationResult", None, True), ("checksConstraint", None, False),
    ("observedElement", None, False), ("observedDirection", None, False),
    ("hasObservabilityResult", None, True), ("hasHandOcclusionResult", None, True),
    ("hasAssessment", "assessmentOf", False), ("assessesConstraint", None, True),
    ("assessesElement", None, False), ("assessesSightLine", None, False), ("assessesPair", None, False),
    ("assessesEpisodeCheck", None, False), ("servesObjective", None, False), ("securesConstraint", None, False),
    ("assessedByMeasure", None, False), ("hasAvailability", None, True), ("hasObjective", None, False),
    ("hasHardConstraint", None, False), ("hasDecisionVariable", None, False), ("usesHeuristic", None, False),
    ("hasEpistemicStatus", None, False),
    ("mapOfDesign", None, False), ("mapAtLift", None, True), ("mapForHand", None, True),
    ("coversWorkVolume", None, False), ("voxelOfMap", None, True), ("inVoxel", None, False),
    ("inUsingHandReachVoxel", None, True), ("hasReachabilityResult", None, True), ("hasHeadViewResult", None, True),
    ("hasTaskFeasibility", None, False), ("forPerceptionTask", None, True),
]
SUBPROPERTIES = [("pairFirst", "pairMember"), ("pairSecond", "pairMember"), ("inUsingHandReachVoxel", "inVoxel")]
D, S = XSD.double, XSD.string
DATA_PROPERTIES = [
    ("elementName", S), ("topHeightM", D), ("distanceFromWorkPlaceM", D), ("footprintX", D), ("footprintY", D),
    ("footprintShape", S), ("evidenceLabel", S), ("surfaceTopHeightM", D), ("zoneKind", S), ("zoneSideName", S),
    ("boardZoneKind", S), ("handSide", S), ("resultCode", S), ("gridDistanceM", D), ("depressionDeg", D),
    ("gapM", D), ("sideName", S), ("boardAcrossM", D), ("boardDepthM", D), ("variantKind", S), ("heuristicId", S),
    ("heuristicText", S), ("objectiveName", S), ("hardConstraintCode", S), ("liftLevel", S), ("counterTopM", D),
    ("cameraAboveSurfaceM", D), ("shoulderAboveSurfaceM", D), ("decisionVariableName", S), ("measuredValue", D),
    ("designName", S), ("approachSightAngleDeg", D), ("observabilityThresholdDeg", D),
    ("reachabilityIndex", D), ("reachabilityThreshold", D), ("voxelX", D), ("voxelY", D), ("voxelZ", D),
    ("viewDistanceM", D), ("mmPerPixel", D), ("depthNoiseMm", D), ("fromVerticalDeg", D), ("taskRequirement", S),
]
# the module's definitions (scene-arrangement-dl.md, ## Definitions), in the form krrood classifies: an intersection of
# named classes, "some" with a named filler, and unions of these. AdmissibleLayout (a complement) is answered by a query
# with negation under the closure (layout_queries.json L03).
DEFINED = [
    ("RequiredItem", ("and", "LayoutElement", ("some", "usedByHand", "Hand"))),
    ("ReachableReading", ("and", "ReachMeasurement", ("some", "hasReachResult", "ReachableResult"))),
    ("UnreachableReading", ("and", "ReachMeasurement", ("some", "hasReachResult", "NotReachableResult"))),
    ("UnknownReachReading", ("and", "ReachMeasurement", ("some", "hasReachResult", "UnknownReachResult"))),
    ("ReachableByUsingHand", ("and", "RequiredItem", ("some", "usingHandReach", "ReachableReading"))),
    ("ItemOutOfReach", ("and", "RequiredItem", ("some", "usingHandReach", "UnreachableReading"))),
    ("ItemWithUnknownReach", ("and", "RequiredItem", ("some", "usingHandReach", "UnknownReachReading"))),
    ("OccludedSightLine", ("and", "SightLine", ("some", "hasSightResult", "OccludedSight"))),
    ("OccludedItem", ("and", "LayoutElement", ("some", "hasSightLine", "OccludedSightLine"))),
    ("Occluder", ("and", "LayoutElement", ("some", "occludesSightLine", "SightLine"))),
    ("CrowdedPair", ("and", "ClearanceMeasurement", ("some", "hasClearanceResult", "BelowMarginResult"))),
    ("InterpenetratingPair", ("and", "ClearanceMeasurement", ("some", "hasClearanceResult", "Interpenetration"))),
    ("CrowdedItem", ("and", "LayoutElement", ("some", "inClearancePair", "CrowdedPair"))),
    ("RightHandItemOnLeft", ("and", "LayoutElement", ("some", "usedByHand", "RightHand"),
                             ("some", "inZone", "LeftSideZone"))),
    ("LeftHandItemOnRight", ("and", "LayoutElement", ("some", "usedByHand", "LeftHand"),
                             ("some", "inZone", "RightSideZone"))),
    ("HandCrossingPlacement", ("and", "LayoutElement", ("or", "RightHandItemOnLeft", "LeftHandItemOnRight"))),
    ("HeightOrderViolator", ("and", "LayoutElement", ("some", "isTallerInnerOf", "HeightOrderInversion"))),
    ("FailedBoardBudget", ("and", "BoardBudgetCheck", ("or", ("some", "hasAcrossResult", "BudgetShort"),
                                                       ("some", "hasDepthResult", "BudgetShort"),
                                                       ("some", "hasOrientationResult", "BudgetShort")))),
    ("UndersizedBoard", ("and", "LayoutElement", ("some", "hasBoardBudget", "FailedBoardBudget"))),
    ("PendingMeasurement", ("and", "LayoutMeasurement", ("some", "hasCheckResult", "CheckPending"))),
    ("FailedMeasurement", ("and", "LayoutMeasurement", ("some", "hasCheckResult", "CheckFailed"))),
    ("FailedStartPostureCheck", ("and", "StartPostureClearanceCheck", ("some", "hasCheckResult", "CheckFailed"))),
    ("CompromisedWorkingHeight", ("and", "WorkingHeightConfiguration",
                                  ("some", "hasEffectReading", "FailedStartPostureCheck"))),
    ("SuspectReachReading", ("and", "ReachMeasurement", ("some", "takenAtWorkingHeight", "CompromisedWorkingHeight"))),
    ("PoorlyObservableApproach", ("and", "ApproachObservation", ("some", "hasObservabilityResult", "PoorlyObservable"))),
    ("HandOccludedApproach", ("and", "ApproachObservation", ("some", "hasHandOcclusionResult", "OccludedSight"))),
    ("BlindVoxel", ("and", "Voxel", ("some", "hasHeadViewResult", "OccludedSight"))),
    ("ItemInBlindZone", ("and", "LayoutElement", ("some", "inVoxel", "BlindVoxel"))),
    ("FailedExamination", ("and", "TaskFeasibility", ("some", "forPerceptionTask", "ExamineTask"),
                           ("some", "hasCheckResult", "CheckFailed"))),
    ("FailedInspection", ("and", "TaskFeasibility", ("some", "forPerceptionTask", "InspectTask"),
                          ("some", "hasCheckResult", "CheckFailed"))),
    ("VoxelNotExaminable", ("and", "Voxel", ("some", "hasTaskFeasibility", "FailedExamination"))),
    ("VoxelNotInspectable", ("and", "Voxel", ("some", "hasTaskFeasibility", "FailedInspection"))),
    ("ItemNotExaminableFromStance", ("and", "LayoutElement", ("some", "inVoxel", "VoxelNotExaminable"))),
    ("ItemNotInspectableFromStance", ("and", "LayoutElement", ("some", "inVoxel", "VoxelNotInspectable"))),
    ("PoorlyReachableVoxel", ("and", "Voxel", ("some", "hasReachabilityResult", "PoorReachability"))),
    ("PlacePoorlyReachable", ("and", "RequiredItem", ("some", "inUsingHandReachVoxel", "PoorlyReachableVoxel"))),
    ("ViolatedReachAssessment", ("and", "ReachAssessment", ("some", "assessesElement", "ItemOutOfReach"))),
    ("UndecidedReachAssessment", ("and", "ReachAssessment", ("some", "assessesElement", "ItemWithUnknownReach"))),
    ("ViolatedVisibilityAssessment", ("and", "VisibilityAssessment", ("some", "assessesSightLine", "OccludedSightLine"))),
    ("ViolatedPenetrationAssessment", ("and", "PenetrationAssessment", ("or", ("some", "assessesPair", "InterpenetratingPair"),
                                                                        ("some", "assessesEpisodeCheck", "FailedMeasurement")))),
    ("UndecidedPenetrationAssessment", ("and", "PenetrationAssessment", ("some", "assessesEpisodeCheck", "PendingMeasurement"))),
    ("ViolatedStallAssessment", ("and", "StallAssessment", ("some", "assessesEpisodeCheck", "FailedMeasurement"))),
    ("UndecidedStallAssessment", ("and", "StallAssessment", ("some", "assessesEpisodeCheck", "PendingMeasurement"))),
    ("ViolatedAssessment", ("and", "ConstraintAssessment", ("or", "ViolatedReachAssessment", "ViolatedVisibilityAssessment",
                                                             "ViolatedPenetrationAssessment", "ViolatedStallAssessment"))),
    ("UndecidedAssessment", ("and", "ConstraintAssessment", ("or", "UndecidedReachAssessment",
                                                              "UndecidedPenetrationAssessment", "UndecidedStallAssessment"))),
    ("LayoutViolatingHardConstraint", ("and", "SceneLayout", ("some", "hasAssessment", "ViolatedAssessment"))),
    ("LayoutWithUndecidedHardConstraint", ("and", "SceneLayout", ("some", "hasAssessment", "UndecidedAssessment"))),
    ("LayoutWithOcclusion", ("and", "SceneLayout", ("some", "hasLayoutElement", "OccludedItem"))),
    ("LayoutWithHandCrossing", ("and", "SceneLayout", ("some", "hasLayoutElement", "HandCrossingPlacement"))),
    ("LayoutWithHeightOrderViolation", ("and", "SceneLayout", ("some", "hasLayoutElement", "HeightOrderViolator"))),
    ("LayoutWithUndersizedBoard", ("and", "SceneLayout", ("some", "hasLayoutElement", "UndersizedBoard"))),
    ("TestedHeuristic", ("and", "PlacementHeuristic", ("some", "testedByAblation", "AblationVariant"))),
    ("PendingMeasure", ("and", "MeasureKind", ("some", "hasAvailability", "CheckPending"))),
    ("HeuristicAwaitingMeasures", ("and", "PlacementHeuristic", ("some", "assessedByMeasure", "PendingMeasure"))),
]

# ---------------------------------------------------------------------------------------------------- tables
ROLE = {"WorkSurface": "work_surface", "Ingredient": "ingredient", "Tool": "tool", "ToolHome": "tool_home",
        "ServingPlace": "serving_place", "StagedResult": "staged_result", "ResultPlace": "result_place",
        "ToolChangerStation": "tool_changer_station"}
KIND = {"CuttingBoard": "CuttingBoard", "Avocado": "Avocado", "ToolHolder": "ToolHolder", "Knife": "Knife",
        "Spoon": "Spoon", "SeedPlace": "SeedPlace", "Plate": "ServingPlate", "AvocadoHalf": "FruitHalf",
        "Lemon": "Lemon", "Bowl": "KitchenBowl", "EggCarton": "EggCarton", "Tomato": "Tomato", "Cup": "CatchCup",
        "BreadRack": "BreadRack", "ButterDish": "ButterDish", "Tray": "IngredientTray", "Cheese": "CheeseSlices",
        "Lettuce": "LettuceLeaves", "StrikeSpot": "StrikeSpot", "BreadSlices": "BreadRack",
        "ProbeModule": "StationSlot", "GripperModule": "StationSlot", "FinrayModule": "StationSlot"}
MODULE = {"ProbeModule": ("module_probe", "SqueezeProbe"), "GripperModule": ("module_gripper", "ParallelGripper"),
          "FinrayModule": ("module_finray", "FinRayGripper")}
ZONE_CLASS = {"work_place": "WorkPlaceZone", "tool_zone_right": "ToolZone", "staging_left": "StagingZone",
              "supply_back": "SupplyZone", "free_front": "FreeFrontZone"}
ZONE_KIND = {"work_place": "work_place", "tool_zone_right": "tool_zone", "staging_left": "staging",
             "supply_back": "supply", "free_front": "free_front"}
REACH = {"reachable": "res_reachable", "not reachable": "res_not_reachable",
         "outside the measured grid": "res_outside_grid"}          # anything starting "not measured": res_not_measured
RESULTS = [("res_reachable", "ReachableResult", "reachable"), ("res_not_reachable", "NotReachableResult", "not_reachable"),
           ("res_not_measured", "NotMeasuredReach", "not_measured"),
           ("res_outside_grid", "OutsideMeasuredGrid", "outside_the_measured_grid"),
           ("res_clear", "ClearSight", "clear"), ("res_occluded", "OccludedSight", "occluded"),
           ("res_clear_of_margin", "ClearOfMargin", "clear_of_the_margin"),
           ("res_within_margin", "WithinMarginResult", "below_the_margin"),
           ("res_overlap", "Interpenetration", "interpenetrating"),
           ("res_budget_met", "BudgetMet", "budget_met"), ("res_budget_short", "BudgetShort", "budget_short"),
           ("res_well_observable", "WellObservable", "well_observable"),
           ("res_poorly_observable", "PoorlyObservable", "poorly_observable"),
           ("res_passed", "CheckPassed", "passed"), ("res_failed", "CheckFailed", "failed"),
           ("res_pending", "CheckPending", "pending")]
HARD = [("hc_no_penetration", "NoPenetrationConstraint", "no_penetration"),
        ("hc_reach", "ReachabilityConstraint", "reachable_by_the_using_hand"),
        ("hc_visibility", "VisibilityConstraint", "visible"),
        ("hc_no_stall", "NoMotionStallConstraint", "no_motion_stall")]
OBJECTIVES = [("objective_robust", "RobustnessObjective", "robust"),
              ("objective_effective", "EffectivenessObjective", "effective"),
              ("objective_efficient", "EfficiencyObjective", "efficient"),
              ("objective_flexible", "FlexibilityObjective", "flexible")]
# measures that assess the heuristics (workbench optimisation and scene_templates.py "Measures for P13-P16"), with what
# data/layout_facts.json holds today: passed = available in the facts, pending = not measured, failed = a check
# that failed (the start posture, REPORTED)
MEASURES = {
    "reach_from_above_right": ("available (right arm, from above; SIMULATION, suspect: start posture)", "res_passed"),
    "reach_from_above_left": ("not measured (left-arm map rerun pending)", "res_pending"),
    "reach_from_side": ("not measured", "res_pending"), "reach_at_use_pose": ("not measured", "res_pending"),
    "sight_lines": ("available (SIMULATION camera, DESIGN footprints)", "res_passed"),
    "camera_depression": ("available (on every sight line)", "res_passed"),
    "clearance_at_rest": ("available (DESIGN footprints)", "res_passed"),
    "swept_volume_clearance": ("not measured", "res_pending"),
    "height_order": ("available (DESIGN heights)", "res_passed"),
    "board_budget": ("available (DERIVED)", "res_passed"),
    "hand_sides": ("available (zones and using hands of the template)", "res_passed"),
    "physics_monitor_episode": ("not run (stage 2)", "res_pending"),
    "motion_stall_episode": ("not run (stage 2)", "res_pending"),
    "start_posture_clearance": ("SIMULATION passed at 0.90 m / MID (scene check)", "res_passed"),
    "shoulder_height": ("not measured", "res_pending"),
    "manipulability": ("not measured", "res_pending"),
    "joint_limit_margin": ("not measured", "res_pending"),
    "force_transmission": ("not measured", "res_pending"),
    "expected_failure_under_belief": ("not measured (mental simulation)", "res_pending"),
    "lateral_clearance": ("not measured", "res_pending"),
    "approach_observability": ("DERIVED here from the facts' camera and item positions", "res_passed"),
    "reachability_map": ("available at lift MID (data/capability, SIMULATION, kinematic, lower bound)", "res_passed"),
    "perceivability_map": ("available at lift LOW / MID / HIGH (data/capability, SIMULATION; camera resolution and "
                           "depth noise ILLUSTRATIVE)", "res_passed"),
}
# our reading of the principles (construction): objectives served, hard constraints secured, measures that assess
HEURISTIC_MAP = {
    "P1": (["effective", "efficient"], ["hc_reach"], ["reach_from_above_right", "reach_from_above_left", "manipulability"]),
    "P2": (["robust"], ["hc_visibility"], ["sight_lines", "camera_depression", "perceivability_map"]),
    "P3": (["efficient"], ["hc_reach"], ["reach_from_above_right", "reach_from_above_left", "reachability_map"]),
    "P4": (["robust"], ["hc_no_penetration", "hc_no_stall"], ["clearance_at_rest", "swept_volume_clearance"]),
    "P5": (["efficient", "robust"], ["hc_reach"], ["reach_from_above_right", "clearance_at_rest"]),
    "P6": (["efficient"], [], ["hand_sides"]),
    "P7": (["efficient", "flexible"], ["hc_reach"], ["clearance_at_rest", "reach_from_above_right"]),
    "P8": (["robust"], ["hc_no_penetration"], ["clearance_at_rest", "physics_monitor_episode"]),
    "P9": (["flexible"], [], []),
    "P10": (["robust"], ["hc_no_penetration", "hc_reach", "hc_visibility", "hc_no_stall"],
            ["clearance_at_rest", "reach_from_above_right", "sight_lines", "physics_monitor_episode"]),
    "P11": (["robust", "effective"], [], ["board_budget"]),
    "P12": (["robust"], ["hc_visibility", "hc_reach"], ["height_order", "sight_lines"]),
    "P13": (["robust"], ["hc_reach", "hc_visibility", "hc_no_penetration"],
            ["start_posture_clearance", "shoulder_height", "camera_depression", "reach_from_above_right",
             "perceivability_map", "reachability_map"]),
    "P14": (["robust"], ["hc_visibility"], ["expected_failure_under_belief", "lateral_clearance", "reach_from_side",
                                             "approach_observability"]),
    "P15": (["efficient", "effective"], [], ["joint_limit_margin", "reach_at_use_pose"]),
    "P16": (["effective"], [], ["manipulability", "force_transmission"]),
}
DECISION_VARIABLES = ["board position", "holder positions", "station positions", "plate position", "supply position",
                      "seed corner", "robot stance", "start pose", "working height (counter top relative to shoulder "
                      "and head camera; chosen in investigation setups, given in a kitchen and compensated by the lift)"]


def heuristics() -> dict[str, str]:
    """P1-P16 from the docstring of cram/scene_templates.py (id -> text)"""
    out, cur = {}, None
    doc = TEMPLATES.read_text().split('"""')[1]
    for line in doc.splitlines():
        m = re.match(r"^  (P\d+)\s+(.*)$", line)
        if m:
            cur = m.group(1)
            out[cur] = m.group(2).strip()
        elif cur and line.startswith("      ") and line.strip():
            out[cur] += " " + line.strip()
        else:
            cur = None
    return out


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def approach(camera, target, d):
    """(angle in deg, 0-90, between approach direction d and the line of sight camera -> target; hand occludes target)"""
    v = [t - c for t, c in zip(target, camera)]
    n = math.sqrt(sum(x * x for x in v))
    ang = math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(d, v)) / n))))
    ang = min(ang, 180.0 - ang)                              # the line of sight is a line: towards or away from the camera
    hand = [t - HAND_STANDOFF_M * x for t, x in zip(target, d)]
    w = [h - c for h, c in zip(hand, camera)]
    s = sum(a * b for a, b in zip(w, v)) / (n * n)          # position of the hand's projection along the sight line
    perp = math.sqrt(max(0.0, sum(x * x for x in w) - (s * n) ** 2))
    return round(ang, 1), (0.0 < s < 1.0 and perp < HAND_RADIUS_M)


# ---------------------------------------------------------------------------------------------------- build
def tbox() -> Graph:
    T = Graph()
    T.bind("avo", AVO), T.bind("dul", DUL)
    o = URIRef(str(AVO).rstrip("#") + "/scene-arrangement-kb")
    T.add((o, RDF.type, OWL.Ontology))
    T.add((o, RDFS.comment, Literal("The scene-arrangement vocabulary the layout KB uses (avocado_explorer/layout_kb.py), "
                                    "a krrood-readable subset of the CRAM L2 module scene-arrangement exported under avo:.")))
    def ref(x):
        return x if isinstance(x, URIRef) else V(x)
    for c, sup in CLASSES:
        T.add((V(c), RDF.type, OWL.Class)), T.add((V(c), RDFS.subClassOf, ref(sup)))
    for group in DISJOINT:
        for a in group:
            for b in group:
                if a != b:
                    T.add((V(a), OWL.disjointWith, V(b)))
    for p, inv, func in OBJECT_PROPERTIES:
        T.add((V(p), RDF.type, OWL.ObjectProperty))
        if func:
            T.add((V(p), RDF.type, OWL.FunctionalProperty))
        if inv:
            T.add((V(inv), RDF.type, OWL.ObjectProperty)), T.add((V(inv), OWL.inverseOf, V(p)))
    for p, sup in SUBPROPERTIES:
        T.add((V(p), RDFS.subPropertyOf, V(sup)))
    for p, rng in DATA_PROPERTIES:
        T.add((V(p), RDF.type, OWL.DatatypeProperty)), T.add((V(p), RDFS.range, rng))

    def expr(e):
        if isinstance(e, str):
            return V(e)
        if e[0] == "some":
            r = BNode()
            T.add((r, RDF.type, OWL.Restriction)), T.add((r, OWL.onProperty, AVO[e[1]]))
            T.add((r, OWL.someValuesFrom, AVO[e[2]]))
            return r
        n = BNode()
        T.add((n, RDF.type, OWL.Class))
        Collection(T, (lst := BNode()), [expr(x) for x in e[1:]])
        T.add((n, {"and": OWL.intersectionOf, "or": OWL.unionOf}[e[0]], lst))
        return n

    for name, e in DEFINED:
        T.add((V(name), RDF.type, OWL.Class)), T.add((V(name), RDFS.subClassOf, AVO[e[1]]))
        T.add((V(name), OWL.equivalentClass, expr(e)))
    return T


def build(facts_path: Path = FACTS) -> dict:
    F = json.loads(Path(facts_path).read_text())
    T = tbox()
    A = Graph()
    A.bind("avo", AVO), A.bind("lay", LAY), A.bind("inst", INST)

    def ind(name, *classes, label=None, ns=LAY):
        s = ns[name]
        for c in classes:
            A.add((s, RDF.type, V(c)))
        A.add((s, RDFS.label, Literal(label or name)))
        return s

    def lit(s, p, v, dt=None):
        if v is not None:
            A.add((s, V(p), Literal(round(v, 4) if isinstance(v, float) else v,
                                      datatype=dt or (XSD.double if isinstance(v, float) else None))))

    rel = lambda s, p, o: A.add((s, V(p), o))   # noqa: E731
    for n, c, code in RESULTS:
        lit(ind(n, c), "resultCode", code)
    hand = {"left": ind("hand_left", "LeftHand"), "right": ind("hand_right", "RightHand")}
    lit(hand["left"], "handSide", "left"), lit(hand["right"], "handSide", "right")
    roles = {k: ind("role_" + v, "ItemRole", label=v.replace("_", " ")) for k, v in ROLE.items()}
    hc = {}
    for n, c, code in HARD:
        hc[n] = ind(n, c, label=code.replace("_", " "))
        lit(hc[n], "hardConstraintCode", code)
    obj = {}
    for n, c, name in OBJECTIVES:
        obj[name] = ind(n, c, label=name)
        lit(obj[name], "objectiveName", name)
    approaches = {k: ind("approach_" + k, "ApproachDirection", label=k.replace("_", " ")) for k in APPROACHES}

    # the counter, its zones, the stance, the camera, the working height
    counter = ind("counter", "Counter", label="the counter (CT1 kitchen)")
    lit(counter, "surfaceTopHeightM", float(F["counter_top"])), lit(counter, "evidenceLabel", "SIMULATION (twin kitchen)")
    zones = {}
    for z, ((x0, x1), (y0, y1)) in F["zones"].items():
        side = "RightSideZone" if y1 <= 0 else "LeftSideZone" if y0 >= 0 else "CentreZone"
        zones[z] = ind("zone_" + z, ZONE_CLASS[z], side, label=z.replace("_", " "))
        rel(zones[z], "isZoneOfCounter", counter)
        lit(zones[z], "zoneKind", ZONE_KIND[z])
        lit(zones[z], "zoneSideName", {"RightSideZone": "right", "LeftSideZone": "left", "CentreZone": "centre"}[side])
    camera = ind("head_camera", "HeadCamera", label="GARMI head camera (optical frame)")
    lit(camera, "evidenceLabel", F["camera_status"])
    stance = ind("stance_CT1", "WorkingStance", label="CT1 working stance")
    rel(stance, "hasHeadCamera", camera)
    cam_pose = json.loads(CAMERA_POSE.read_text()) if CAMERA_POSE.exists() else {}
    m = re.search(r"torso (\w+)", cam_pose.get("stance", ""))
    lift_now = m.group(1) if m else None
    lifts = {}
    for lv in ("LOW", "MID", "HIGH"):
        lifts[lv] = ind("lift_" + lv, "TorsoLiftSetting", label=f"GARMI TorsoState {lv}")
        lit(lifts[lv], "liftLevel", lv)
    mode = ind("height_chosen", "WorkingHeightMode", label="chosen in an investigation setup")
    ind("height_given", "WorkingHeightMode", label="given in a real kitchen, compensated by the lift (and the base)")
    cam = F["camera_above_counter"]
    whc = ind(f"whc_{int(round(F['counter_top'] * 100)):03d}_{lift_now or 'unknown'}", "WorkingHeightConfiguration",
              label=f"counter top {F['counter_top']} m, lift {lift_now or 'unknown'}")
    rel(whc, "ofCounter", counter), rel(whc, "heightSetBy", mode)
    lit(whc, "counterTopM", float(F["counter_top"])), lit(whc, "cameraAboveSurfaceM", float(cam[2]))
    lit(whc, "evidenceLabel", f"counter top and camera: data/layout_facts.json ({F['camera_status']}); lift: "
                              f"data/garmi_camera_pose.json stance '{cam_pose.get('stance', '?')}'")
    if lift_now:
        rel(whc, "atLiftSetting", lifts[lift_now])
    effects = []
    for key, cls, res, label in (
            ("start_posture", "StartPostureClearanceCheck",
             "res_" + START_POSTURE_FINDING["result"] if (START_POSTURE_FINDING["counter_top"] == F["counter_top"]
                                                          and START_POSTURE_FINDING["lift"] == lift_now) else "res_pending",
             START_POSTURE_FINDING["label"]),
            ("shoulder_height", "ShoulderHeightReading", "res_pending", "not measured (not in the facts)"),
            ("reach_at_work_height_left", "ReachAtWorkHeightReading", "res_pending", "left-arm map rerun pending"),
            ("manipulability_at_work_height", "ManipulabilityReading", "res_pending", "not measured")):
        r = ind(f"{whc.split('#')[1]}__{key}", cls, label=key.replace("_", " "))
        rel(r, "hasCheckResult", LAY[res]), rel(r, "takenAtWorkingHeight", whc), lit(r, "evidenceLabel", label)
        rel(whc, "hasEffectReading", r)
        effects.append(r)

    # the heuristics, the measures, the optimisation problem
    texts = heuristics()
    status = ind("status_hypothesis", "EpistemicStatus", label="hypothesis (conjectured, to be tested by ablation)")
    measure = {}
    for k, (label, res) in MEASURES.items():
        measure[k] = ind("measure_" + k, "MeasureKind", label=k.replace("_", " "))
        rel(measure[k], "hasAvailability", LAY[res]), lit(measure[k], "evidenceLabel", label)
    heur = {}
    for hid, text in texts.items():
        h = heur[hid] = ind("heuristic_" + hid, "PlacementHeuristic", label=hid)
        lit(h, "heuristicId", hid), lit(h, "heuristicText", text), rel(h, "hasEpistemicStatus", status)
        objs, cons, meas = HEURISTIC_MAP.get(hid, ([], [], []))
        for o in objs:
            rel(h, "servesObjective", obj[o])
        for c in cons:
            rel(h, "securesConstraint", hc[c])
        for x in meas:
            rel(h, "assessedByMeasure", measure[x])
    problem = ind("layout_optimisation", "LayoutOptimisationProblem", label="the avocado preparation's layout optimisation")
    for o in obj.values():
        rel(problem, "hasObjective", o)
    for c in hc.values():
        rel(problem, "hasHardConstraint", c)
    for h in heur.values():
        rel(problem, "usesHeuristic", h)
    for i, v in enumerate(DECISION_VARIABLES):
        x = ind(f"var_{i}", "WorkingHeightVariable" if v.startswith("working height") else "LayoutDecisionVariable",
                label=v)
        lit(x, "decisionVariableName", v), rel(problem, "hasDecisionVariable", x)

    # template, variants, designs, overlays, modules
    template = ind("CT1_dual_arm_prep", "SceneTemplate", label="CT1 dual-arm preparation")
    variants, budgets, seed_corner = {}, {}, {}
    for vname, v in F["variants"].items():
        ablation = re.search(r"-no(P\d+)$", vname)
        vi = variants[vname] = ind("variant_" + safe(vname), "AblationVariant" if ablation else "AsDesignedVariant",
                                   label=f"{vname}: {v['description']}")
        lit(vi, "variantKind", "ablation" if ablation else "as_designed"), rel(vi, "variantOf", template)
        if ablation:
            rel(vi, "ablatesHeuristic", heur[ablation.group(1)]), rel(heur[ablation.group(1)], "testedByAblation", vi)
        bb = v["board_budget"]
        b = budgets[vname] = ind(f"budget_{safe(vname)}", "BoardBudgetCheck", label=f"board budget {vname}")
        for p, ok in (("hasAcrossResult", bb["across_ok"]), ("hasDepthResult", bb["depth_ok"]),
                      ("hasOrientationResult", bb["long_side_across"])):
            rel(b, p, LAY["res_budget_met" if ok else "res_budget_short"])
        lit(b, "boardAcrossM", float(v["board_size"][1])), lit(b, "boardDepthM", float(v["board_size"][0]))
        lit(b, "evidenceLabel", bb["status"])
        for zn, zcls in (("cutting_area", "CuttingArea"), ("result_strip", "ResultStrip"), ("seed_corner", "SeedCorner")):
            bz = ind(f"{safe(vname)}__{zn}", zcls, label=f"{zn.replace('_', ' ')} ({vname})")
            lit(bz, "boardZoneKind", zn)
            if zn == "seed_corner":
                seed_corner[vname] = bz
    for vname, vi in variants.items():
        if A.value(vi, RDF.type) == AVO.AblationVariant:
            rel(vi, "ablationOf", variants[next(n for n in variants if not re.search(r"-noP\d+$", n))])
    designs, modules = {}, {}
    for L in F["layouts"]:
        dname = L["design"]
        if dname not in designs:
            designs[dname] = ind("design_" + dname, "RobotDesign", label=dname, ns=INST)
            lit(designs[dname], "designName", dname)
            ov = ind("overlay_" + dname, "DesignOverlay", label=f"overlay {dname}")
            rel(ov, "overlayFor", designs[dname]), rel(ov, "overlayOf", template)
            for it in L["items"].values():
                if it["kind"] in MODULE:
                    key, cls = MODULE[it["kind"]]
                    modules.setdefault(key, ind(key, cls, label=key.replace("_", " ")))
                    rel(ov, "requiresModule", modules[key])

    # capability maps at the layouts' lift (only if built for the facts' counter top)
    for n, c, code in (("res_adequate_reach", "AdequateReachability", "adequate_reachability"),
                       ("res_poor_reach", "PoorReachability", "poor_reachability")):
        lit(ind(n, c), "resultCode", code)
    tasks = {}
    for n, c, req in PERCEPTION_TASKS:
        tasks[n.split("_", 1)[1]] = ind(n, c, label=n.split("_", 1)[1])
        lit(tasks[n.split("_", 1)[1]], "taskRequirement", req)
    maps = {}
    volume = ind("volume_counter", "WorkVolume", label="the counter's work volume (capability-map grid)")
    for key, f in ([("perceive", CAPABILITY / f"perceive_{(lift_now or '').lower()}.json")] +
                   [(f"reach_{arm}", CAPABILITY / f"reach_{arm}_{(lift_now or '').lower()}.json") for arm in ("right", "left")]):
        if not lift_now or not f.exists():
            continue
        M = json.loads(f.read_text())
        if abs(M.get("counter_top_of_build", -1) - F["counter_top"]) > 1e-6 or M.get("lift") != lift_now:
            continue
        mi = ind(f"map_{key}_{lift_now.lower()}", "PerceivabilityMap" if key == "perceive" else "ReachabilityMap",
                 label=f"{M['kind']} map {key} lift {lift_now}")
        rel(mi, "mapAtLift", lifts[lift_now]), rel(mi, "coversWorkVolume", volume)
        lit(mi, "evidenceLabel", f"{M['status']}; data/capability/{f.name}" + (f"; camera: {M['camera']['status']}, noise "
                                 f"{M['camera']['noise']}" if key == "perceive" else f"; {M.get('solver', '')}"))
        if key != "perceive":
            rel(mi, "mapForHand", hand[key.split("_")[1]])
        maps[key] = (mi, M)
    voxel_cache = {}

    def voxel(key, x, y, z):
        """the map voxel containing the point (nearest grid centre; the grid spacing is 0.05 m)"""
        mi, M = maps[key]
        v = min(M["voxels"], key=lambda w: (w["x"] - x) ** 2 + (w["y"] - y) ** 2 + (w["z"] - z) ** 2)
        if max(abs(v["x"] - x), abs(v["y"] - y), abs(v["z"] - z)) > 0.0251:
            return None                                       # outside the mapped work volume
        name = f"vox_{key}_{v['x']:.2f}_{v['y']:.2f}_{v['z']:.2f}".replace(".", "p")
        if name in voxel_cache:
            return voxel_cache[name]
        vx = voxel_cache[name] = ind(name, "Voxel", label=f"voxel ({v['x']}, {v['y']}, {v['z']}) of {key}")
        rel(vx, "voxelOfMap", mi)
        lit(vx, "voxelX", float(v["x"])), lit(vx, "voxelY", float(v["y"])), lit(vx, "voxelZ", float(v["z"]))
        if key == "perceive":
            rel(vx, "hasHeadViewResult", LAY["res_clear" if v["visible"] else "res_occluded"])
            for k, p in (("dist", "viewDistanceM"), ("mm_per_px", "mmPerPixel"), ("depth_noise_mm", "depthNoiseMm"),
                         ("from_vertical_deg", "fromVerticalDeg")):
                if v.get(k) is not None:
                    lit(vx, p, float(v[k]))
            for t, ti in tasks.items():
                tf = ind(f"{name}__{t}", "TaskFeasibility", label=f"{t} at {name}")
                rel(tf, "forPerceptionTask", ti), rel(tf, "hasCheckResult", LAY["res_passed" if v[t] else "res_failed"])
                lit(tf, "evidenceLabel", M["status"]), rel(vx, "hasTaskFeasibility", tf)
        else:
            lit(vx, "reachabilityIndex", float(v["index"])), lit(vx, "reachabilityThreshold", REACHABILITY_THRESHOLD)
            rel(vx, "hasReachabilityResult",
                LAY["res_poor_reach" if v["index"] < REACHABILITY_THRESHOLD else "res_adequate_reach"])
        return vx

    # the layouts
    lname = lambda L: f"{safe(L['variant'])}_{L['design']}"   # noqa: E731
    elem_of, n_ap = {}, 0
    camera_xyz = F["camera_above_counter"]
    for L in F["layouts"]:
        ln = lname(L)
        lay = ind(ln, "SceneLayout", label=f"{L['variant']} / {L['design']}")
        if L.get("generated_from"):
            A.add((lay, RDF.type, V("GeneratedLayout"))), lit(lay, "evidenceLabel", f"generated: {L['generated_from']}")
        rel(lay, "realizesVariant", variants[L["variant"]]), rel(lay, "forDesign", designs[L["design"]])
        rel(lay, "fromStance", stance), rel(lay, "atWorkingHeight", whc)
        E = {}
        for name, it in L["items"].items():
            e = E[name] = ind(f"{ln}__{name}", "LayoutElement", KIND[it["kind"]], label=f"{name} ({L['variant']}, "
                                                                                       f"{L['design']})")
            elem_of[(ln, name)] = e
            rel(lay, "hasLayoutElement", e), rel(e, "inLayout", lay), rel(e, "inZone", zones[it["zone"]])
            rel(e, "playsItemRole", roles[it["role"]])
            lit(e, "elementName", name), lit(e, "topHeightM", float(it["top_m"]))
            lit(e, "distanceFromWorkPlaceM", float(it["distance_from_work_place_m"]))
            fp = it["footprint"]
            lit(e, "footprintX", float(fp["x"])), lit(e, "footprintY", float(fp["y"])), lit(e, "footprintShape", fp["shape"])
            lit(e, "evidenceLabel", it["status"])
            if it["hand"]:
                rel(e, "usedByHand", hand[it["hand"]])
            if it["kind"] == "CuttingBoard":
                rel(e, "hasBoardBudget", budgets[L["variant"]])
            if it["kind"] == "SeedPlace":
                rel(e, "liesInBoardZone", seed_corner[L["variant"]])
            if it["kind"] in MODULE:
                rel(e, "carriesModule", modules[MODULE[it["kind"]][0]])
            z_abs = F["counter_top"] + it["top_m"]           # the item's top centre, absolute (the maps' z)
            for key in maps:
                vx = voxel(key, fp["x"], fp["y"], z_abs)
                if vx is None:
                    continue
                if key == f"reach_{it['hand']}":
                    rel(e, "inUsingHandReachVoxel", vx)
                rel(e, "inVoxel", vx)
        for name, it in L["items"].items():
            rel(E[name], "restsOn", E[it["rests_on"]] if it["rests_on"] else counter)
            if it["rests_on"] and L["items"][it["rests_on"]]["kind"] == "ToolHolder":
                rel(E[it["rests_on"]], "isHomeOf", E[name])
        # tool-changer stations: the slots in one zone form one station (P7)
        by_zone = {}
        for name, it in L["items"].items():
            if it["role"] == "ToolChangerStation":
                by_zone.setdefault(it["zone"], []).append(name)
        for z, slots in by_zone.items():
            st = ind(f"{ln}__station_{z}", "LayoutElement", "ToolChangerStation", label=f"station {z} ({ln})")
            rel(lay, "hasLayoutElement", st), rel(st, "inLayout", lay), rel(st, "inZone", zones[z])
            rel(st, "playsItemRole", roles["ToolChangerStation"]), lit(st, "elementName", f"station_{z}")
            lit(st, "evidenceLabel", "DERIVED (the slots of one zone form one station, P7)")
            rel(st, "restsOn", counter)
            for s_ in slots:
                rel(st, "hasStationSlot", E[s_]), rel(E[s_], "isSlotOf", st)
            E[f"station_{z}"] = st
        # reach readings
        for name, it in L["items"].items():
            for arm, r in it.get("reach", {}).items():
                m = ind(f"{ln}__{name}__reach_{arm}", "ReachMeasurement", label=f"{arm} arm reach of {name}")
                rel(m, "reachOfElement", E[name]), rel(m, "reachByHand", hand[arm]), rel(m, "measuredIn", lay)
                res = "res_not_measured" if r["status"].startswith("not measured") else REACH[r["status"]]
                rel(m, "hasReachResult", LAY[res])
                lit(m, "evidenceLabel", r.get("measured") or r["status"])
                if r.get("grid_distance_m") is not None:
                    lit(m, "gridDistanceM", float(r["grid_distance_m"]))
                if res != "res_not_measured":
                    rel(m, "takenAtWorkingHeight", whc)
                rel(E[name], "usingHandReach" if arm == it["hand"] else "otherHandReach", m)
        # sight lines
        for s_ in L["sight_lines"]:
            m = ind(f"{ln}__sight__{s_['target']}", "SightLine", label=f"sight line to {s_['target']}")
            rel(m, "sightTarget", E[s_["target"]]), rel(E[s_["target"]], "hasSightLine", m)
            rel(m, "fromCamera", camera), rel(m, "measuredIn", lay), rel(m, "takenAtWorkingHeight", whc)
            rel(m, "hasSightResult", LAY["res_clear" if s_["visible"] else "res_occluded"])
            lit(m, "depressionDeg", float(s_["depression_deg"])), lit(m, "evidenceLabel", F["camera_status"])
            for o in s_["occluded_by"]:
                rel(m, "occludedBy", E[o]), rel(E[o], "occludesSightLine", m)
        # gaps
        for g in L["gaps"]:
            m = ind(f"{ln}__gap__{g['a']}__{g['b']}", "ClearanceMeasurement", label=f"gap {g['a']} / {g['b']}")
            for p, x in (("pairFirst", g["a"]), ("pairSecond", g["b"])):
                rel(m, p, E[x]), rel(m, "pairMember", E[x]), rel(E[x], "inClearancePair", m)
            res = "res_overlap" if g["gap_m"] < 0 else "res_within_margin" if g["below_margin"] else "res_clear_of_margin"
            rel(m, "hasClearanceResult", LAY[res]), rel(m, "measuredIn", lay)
            lit(m, "gapM", float(g["gap_m"])), lit(m, "evidenceLabel", "DESIGN (template footprints)")
        # height order (P12)
        for h in L["height_order_violations"]:
            m = ind(f"{ln}__order__{h['taller_inner']}__{h['lower_outer']}", "HeightOrderInversion",
                    label=f"{h['taller_inner']} taller and nearer than {h['lower_outer']}")
            rel(m, "tallerInner", E[h["taller_inner"]]), rel(E[h["taller_inner"]], "isTallerInnerOf", m)
            rel(m, "lowerOuter", E[h["lower_outer"]]), rel(E[h["lower_outer"]], "isLowerOuterOf", m)
            rel(m, "measuredIn", lay), lit(m, "sideName", h["side"]), lit(m, "evidenceLabel", "DESIGN (template heights)")
        # approach observability (P14), DERIVED
        for name, it in L["items"].items():
            if not it["hand"]:
                continue
            target = (it["footprint"]["x"], it["footprint"]["y"], it["top_m"])
            for k, d in APPROACHES.items():
                ang, occl = approach(camera_xyz, target, d)
                m = ind(f"{ln}__approach__{name}__{k}", "ApproachObservation", label=f"{name} approached {k}")
                rel(m, "observedElement", E[name]), rel(m, "observedDirection", approaches[k]), rel(m, "measuredIn", lay)
                rel(m, "takenAtWorkingHeight", whc)
                lit(m, "approachSightAngleDeg", float(ang)), lit(m, "observabilityThresholdDeg", OBSERVABILITY_THRESHOLD_DEG)
                rel(m, "hasObservabilityResult",
                    LAY["res_poorly_observable" if ang < OBSERVABILITY_THRESHOLD_DEG else "res_well_observable"])
                rel(m, "hasHandOcclusionResult", LAY["res_occluded" if occl else "res_clear"])
                lit(m, "evidenceLabel", f"DERIVED (facts' camera and item positions; hand {HAND_RADIUS_M} m sphere at "
                                        f"{HAND_STANDOFF_M} m pre-grasp standoff, ILLUSTRATIVE)")
                n_ap += 1
        # episode checks (stage 2): pending
        ep = {}
        for k, c in (("penetration", "hc_no_penetration"), ("stall", "hc_no_stall")):
            ep[k] = ind(f"{ln}__episode_{k}", "EpisodeCheck", label=f"episode check: {k}")
            rel(ep[k], "checksConstraint", hc[c]), rel(ep[k], "hasCheckResult", LAY["res_pending"])
            rel(ep[k], "measuredIn", lay)
            lit(ep[k], "evidenceLabel", "PENDING: stage 2 (episodes with the physics monitor) not run; no episode "
                                        "record in data/layout_facts.json")
        # assessments of the hard constraints
        req = [n for n, it in L["items"].items() if it["hand"]]
        for k, cls, c in (("reach", "ReachAssessment", "hc_reach"), ("visibility", "VisibilityAssessment", "hc_visibility"),
                          ("penetration", "PenetrationAssessment", "hc_no_penetration"),
                          ("stall", "StallAssessment", "hc_no_stall")):
            a = ind(f"{ln}__assess_{k}", cls, label=f"{k} assessment ({ln})")
            rel(a, "assessesConstraint", hc[c]), rel(lay, "hasAssessment", a), rel(a, "assessmentOf", lay)
            if k == "reach":
                for n in req:
                    rel(a, "assessesElement", E[n])
            if k == "visibility":
                for n in req:
                    rel(a, "assessesSightLine", LAY[f"{ln}__sight__{n}"])
            if k == "penetration":
                for g in L["gaps"]:
                    rel(a, "assessesPair", LAY[f"{ln}__gap__{g['a']}__{g['b']}"])
                rel(a, "assessesEpisodeCheck", ep["penetration"])
            if k == "stall":
                rel(a, "assessesEpisodeCheck", ep["stall"])
    # ablation layouts -> base layout, elements -> counterparts
    base_variant = next(n for n in F["variants"] if not re.search(r"-noP\d+$", n))
    for L in F["layouts"]:
        if L["variant"] == base_variant or not re.search(r"-noP\d+$", L["variant"]):
            continue                    # only ablations have a base layout (generated layouts stand alone)
        ln, bn = lname(L), f"{safe(base_variant)}_{L['design']}"
        rel(LAY[ln], "baseLayout", LAY[bn])
        for name in L["items"]:
            if (bn, name) in elem_of:
                rel(elem_of[(ln, name)], "counterpartInBase", elem_of[(bn, name)])

    # ------------------------------------------------------------------------ the declared closure
    K = Graph()
    K.bind("avo", AVO), K.bind("lay", LAY)

    def complete(subject, prop, values):
        r = BNode()
        K.add((subject, RDF.type, r)), K.add((r, RDF.type, OWL.Restriction)), K.add((r, OWL.onProperty, V(prop)))
        if values:
            c = BNode()
            Collection(K, (lst := BNode()), sorted(values))
            K.add((c, RDF.type, OWL.Class)), K.add((c, OWL.oneOf, lst)), K.add((r, OWL.allValuesFrom, c))
        else:
            K.add((r, OWL.allValuesFrom, OWL.Nothing))

    def close(cls, props):
        for s_ in set(A.subjects(RDF.type, V(cls))):
            for p in props:
                complete(s_, p, list(A.objects(s_, V(p))))

    # the record is complete by construction: every element, measurement and assessment of a layout is generated from
    # the facts, which list every item, every reach point, every sight line, every pair and every height-order finding
    close("SceneLayout", ["hasLayoutElement", "hasAssessment", "baseLayout"])
    close("LayoutElement", ["usedByHand", "usingHandReach", "hasSightLine", "inClearancePair", "isTallerInnerOf",
                            "hasBoardBudget", "occludesSightLine", "inZone", "inVoxel", "inUsingHandReachVoxel"])
    close("Voxel", ["hasHeadViewResult", "hasTaskFeasibility", "hasReachabilityResult"])
    close("TaskFeasibility", ["hasCheckResult", "forPerceptionTask"])
    close("ReachMeasurement", ["hasReachResult", "takenAtWorkingHeight"])
    close("SightLine", ["hasSightResult", "occludedBy"])
    close("ClearanceMeasurement", ["hasClearanceResult"])
    close("BoardBudgetCheck", ["hasAcrossResult", "hasDepthResult", "hasOrientationResult"])
    close("EpisodeCheck", ["hasCheckResult"])
    close("WorkingHeightConfiguration", ["hasEffectReading"])
    for c in ("StartPostureClearanceCheck", "ShoulderHeightReading", "ReachAtWorkHeightReading", "ManipulabilityReading"):
        close(c, ["hasCheckResult"])
    close("ApproachObservation", ["hasObservabilityResult", "hasHandOcclusionResult"])
    for c in ("ReachAssessment", "VisibilityAssessment", "PenetrationAssessment", "StallAssessment"):
        close(c, ["assessesElement", "assessesSightLine", "assessesPair", "assessesEpisodeCheck"])
    close("PlacementHeuristic", ["testedByAblation", "assessedByMeasure", "servesObjective", "securesConstraint"])
    close("MeasureKind", ["hasAvailability"])

    BUILD.mkdir(exist_ok=True)
    head = "# generated by avocado_explorer/layout_kb.py from data/layout_facts.json (edit the script, not this file)\n"
    for g, f in ((T, FILES[0]), (A, FILES[1]), (K, CLOSURE)):
        f.write_text(head + g.serialize(format="turtle"))
    summary = dict(layouts=len(F["layouts"]), variants=len(F["variants"]), designs=len(designs),
                   classes=len(CLASSES) + len(DEFINED), defined=len(DEFINED),
                   object_properties=len(OBJECT_PROPERTIES), data_properties=len(DATA_PROPERTIES),
                   elements=len(set(A.subjects(RDF.type, AVO.LayoutElement))),
                   reach_readings=len(set(A.subjects(RDF.type, AVO.ReachMeasurement))),
                   sight_lines=len(set(A.subjects(RDF.type, AVO.SightLine))),
                   pairs=len(set(A.subjects(RDF.type, AVO.ClearanceMeasurement))),
                   approach_observations=n_ap, capability_maps=sorted(maps), voxels=len(voxel_cache), heuristics=len(heur), triples_tbox=len(T), triples_abox=len(A),
                   closure_axioms=len(list(K.subjects(RDF.type, OWL.Restriction))), lift=lift_now)
    (BUILD / "layout_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


# ---------------------------------------------------------------------------------------------------- the engine
def questions() -> dict:
    return json.loads(QUERIES.read_text())


class LayoutKB:
    """krrood's OWL importer over the layout KB and a KnowRob entity query engine in both worlds (open, closure)"""

    def __init__(self):
        from krrood.ontomatic.knowrob_queries.closure import DeclaredClosure
        from krrood.ontomatic.knowrob_queries.engine import KnowRobQueryEngine, WorldAnswer
        from krrood.ontomatic.owl_import.class_generation import OntologyIndividual
        from krrood.ontomatic.owl_import.knowledge_base import OntologyKnowledgeBase

        class Engine(KnowRobQueryEngine):
            def shown_value(self, value):
                if isinstance(value, OntologyIndividual):
                    return value.iri
                return super().shown_value(value)

        WorldAnswer.maximum_shown_undetermined = 10_000
        if not all(f.exists() for f in FILES + [CLOSURE]):
            build()
        q = questions()
        self.kb = OntologyKnowledgeBase.from_files([str(f) for f in FILES])
        self.engine = Engine(self.kb, q["prefixes"], q["default_namespace"], closure=DeclaredClosure.from_turtle(CLOSURE))

    def ask(self, query: str, maximum_rows: int = 2000) -> dict:
        a = self.engine.answer(query, maximum_rows=maximum_rows)

        def world(w):
            if w is None:
                return None
            return dict(status=w.status.value, rows=[[str(v) for v in r] for r in w.rows],
                        undetermined=[[str(v) for v in r] for r in w.undetermined_rows])
        return dict(query=query, status=a.status.value, message=a.message, columns=list(a.columns),
                    open=world(a.open_world), closed=world(a.declared_closure), ms=a.elapsed_milliseconds)


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
    sys.exit(0)
