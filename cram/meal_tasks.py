"""Meal-preparation tasks as requirements for the scene generator (cram/scene_generator.py): what each task needs on
the counter (ingredients, tools, containers, the work surface), which hand uses each item, the order of use, the
approach the robot prefers, and the space the task needs on the board. DESIGN values; heights and footprints from the
food twins' registers where they exist (avocado, lemon, tomato, egg), otherwise ILLUSTRATIVE.

Hands: "left" / "right" / "either" (a serving or waste place either hand may use: placed where at least one reaches).

Item catalogue: kind, role, footprint ("rect", depth x, width y) or ("circle", r), height, approach, status.
"""
from __future__ import annotations

CATALOGUE = {
    # the work surface is sized by the tasks' board budgets (heuristic P11)
    "board": ("CuttingBoard", "WorkSurface", None, 0.04, "from above", "DESIGN"),
    "knife": ("Knife", "Tool", ("rect", 0.03, 0.24), 0.02, "from above", "ILLUSTRATIVE"),
    "spoon": ("Spoon", "Tool", ("rect", 0.04, 0.18), 0.02, "from above", "ILLUSTRATIVE"),
    "knife_holder": ("ToolHolder", "ToolHome", ("rect", 0.09, 0.30), 0.045, None, "DESIGN"),
    "spoon_holder": ("ToolHolder", "ToolHome", ("rect", 0.09, 0.30), 0.045, None, "DESIGN"),
    "plate": ("Plate", "ServingPlace", ("circle", 0.12), 0.015, "from above", "DESIGN"),
    "bowl": ("Bowl", "Container", ("circle", 0.08), 0.07, "from the side", "ILLUSTRATIVE"),
    "waste_bowl": ("Bowl", "WastePlace", ("circle", 0.06), 0.05, "from above", "ILLUSTRATIVE"),
    "avocado": ("Avocado", "Ingredient", ("circle", 0.0325), 0.065, "from the side", "SOURCED (avocado_4)"),
    "lemon": ("Lemon", "Ingredient", ("circle", 0.03), 0.06, "from the side", "SOURCED-VERIFY"),
    "tomato": ("Tomato", "Ingredient", ("circle", 0.035), 0.06, "from the side", "ILLUSTRATIVE"),
    "egg_carton": ("EggCarton", "Supply", ("rect", 0.11, 0.18), 0.07, "from above", "ILLUSTRATIVE"),
}

TASKS = {
    "avocado_prep": dict(
        description="halve an avocado round the seed, remove the seed, slice, plate (the avocado scenario)",
        items={"avocado": "left", "knife": "right", "spoon": "right", "plate": "either", "waste_bowl": "either"},
        tools_on_holders=["knife", "spoon"],
        order=["avocado", "knife", "spoon", "knife", "plate", "waste_bowl"],
        board_budget=(0.30, 0.45)),
    "lemon_wedges": dict(
        description="cut a lemon into wedges and put them on the plate",
        items={"lemon": "left", "knife": "right", "plate": "either"},
        tools_on_holders=["knife"], order=["lemon", "knife", "plate"], board_budget=(0.25, 0.35)),
    "crack_eggs": dict(
        description="crack two eggs into a bowl, shells into the waste bowl (the egg-cracking activity)",
        items={"egg_carton": "left", "bowl": "right", "waste_bowl": "either"},
        tools_on_holders=[], order=["egg_carton", "bowl", "waste_bowl"], board_budget=None),
    "tomato_slices": dict(
        description="slice a tomato and plate the slices",
        items={"tomato": "left", "knife": "right", "plate": "either"},
        tools_on_holders=["knife"], order=["tomato", "knife", "plate"], board_budget=(0.30, 0.40)),
}


def requirements(task_names):
    """the union of the selected tasks' needs: item -> using hand(s), use count, holders, board size"""
    items, uses, holders, budget = {}, {}, set(), (0.0, 0.0)
    for t in task_names:
        T = TASKS[t]
        for it, hand in T["items"].items():
            items.setdefault(it, set()).add(hand)
        for it in T["order"]:
            uses[it] = uses.get(it, 0) + 1
        holders |= set(T["tools_on_holders"])
        if T["board_budget"]:
            budget = (max(budget[0], T["board_budget"][0]), max(budget[1], T["board_budget"][1]))
    return dict(items=items, uses=uses, holders=sorted(holders), board=budget if budget[0] else None)

# the perception task (RoboKudo query type) each item is involved in: the layout must make it achievable (P2)
PERCEIVE = {"board": "inspect", "avocado": "inspect", "lemon": "detect", "tomato": "detect", "egg_carton": "detect",
            "knife": "detect", "spoon": "detect", "plate": "examine", "bowl": "examine", "waste_bowl": "detect",
            "knife_holder": None, "spoon_holder": None}
