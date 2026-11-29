"""Meal-preparation tasks as requirements for the scene generator (cram/scene_generator.py): what each task needs on
the counter (ingredients, tools, containers, the work surface), which hand uses each item, the order of use, the
approach the robot prefers, and the space the task needs on the board. DESIGN values; heights and footprints from the
food twins' registers where they exist (avocado, lemon, tomato, egg), otherwise ILLUSTRATIVE.

Hands: "left" / "right" / "both" (both hands work at it: both must reach) / "either" (a serving or waste place either hand may use: placed where at least one reaches).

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
    "bread_slices": ("BreadSlices", "Supply", ("rect", 0.11, 0.11), 0.06, "from the side", "ILLUSTRATIVE (stack of 4 slices)"),
    # presented for a gripper: slices stand upright in a rack and are taken from above by their top edge (a lying slice is
    # 110 mm wide, wider than the hand's 80 mm opening, and its underside rests on the next slice)
    "bread_rack": ("BreadRack", "Supply", ("rect", 0.12, 0.13), 0.13, "from above", "ILLUSTRATIVE (3 slices upright)"),
    "butter_dish": ("ButterDish", "Ingredient", ("rect", 0.09, 0.13), 0.05, "from above", "ILLUSTRATIVE"),
    "butter_knife": ("Knife", "Tool", ("rect", 0.03, 0.20), 0.02, "from above", "ILLUSTRATIVE (spreading knife)"),
    "butter_knife_holder": ("ToolHolder", "ToolHome", ("rect", 0.09, 0.30), 0.045, None, "DESIGN"),
    "cheese": ("Cheese", "Ingredient", ("rect", 0.10, 0.10), 0.02, "from the side", "ILLUSTRATIVE (2 slices)"),
    "lettuce": ("Lettuce", "Ingredient", ("circle", 0.06), 0.02, "from above", "ILLUSTRATIVE (leaves)"),
    # wide enough for cheese, tomato and lettuce side by side with the 5 cm planner margin between them (0.29 m of
    # food + 2 x 0.05 m + edges): a cost of the tray the first P17 comparison did not see
    "ingredient_tray": ("Tray", "Container", ("rect", 0.14, 0.42), 0.015, "from the side",
                        "ILLUSTRATIVE (mise en place tray)"),
    "cup": ("Cup", "Container", ("circle", 0.045), 0.08, "from the side", "ILLUSTRATIVE (small catch cup)"),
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
        description="pick an egg from the carton, crack it on the flat board (not the rim), open it with both hands over "
                    "a small catch cup, inspect (shell? yolk whole?), pour the cup into the bowl, shells into the waste "
                    "bowl (food/egg_tasks.py PickUpEgg, CrackEgg; the egg-cracking activity)",
        items={"egg_carton": "either", "cup": "both", "bowl": "either", "waste_bowl": "either"},
        on_board=("cup", 0.0, 0.10),            # the catch cup on the board's left half, the right half to crack on
        tools_on_holders=[], order=["egg_carton", "cup", "cup", "bowl", "waste_bowl"], board_budget=(0.25, 0.40)),
    "make_sandwich": dict(
        description="take two bread slices, butter the first on the board (the holding hand steadies it, the tool hand "
                    "spreads), layer cheese, tomato slices and lettuce, put the second slice on top, cut diagonally, plate "
                    "both halves; the tomato is sliced on the board first",
        items={"bread_rack": "left", "butter_dish": "left", "butter_knife": "right", "cheese": "left",
               "tomato": "left", "lettuce": "left", "knife": "right", "plate": "either"},
        on_board=False,                         # the board stays free: the sandwich is built on it
        tools_on_holders=["butter_knife", "knife"],
        order=["bread_rack", "butter_knife", "butter_dish", "tomato", "knife", "cheese", "lettuce", "bread_rack",
               "knife", "plate", "plate"],
        board_budget=(0.30, 0.45)),
    "make_sandwich_tray": dict(            # heuristic P17 candidate: the prepared ingredients on one tray (mise en place)
        description="as make_sandwich, but cheese, tomato and lettuce wait on one tray in the order they are used",
        items={"bread_rack": "left", "butter_dish": "left", "butter_knife": "right", "cheese": "left",
               "tomato": "left", "lettuce": "left", "knife": "right", "plate": "either"},
        kit=("ingredient_tray", "left", ["cheese", "tomato", "lettuce"]),   # nearest the board first
        on_board=False, tools_on_holders=["butter_knife", "knife"],
        order=["bread_rack", "butter_knife", "butter_dish", "tomato", "knife", "cheese", "lettuce", "bread_rack",
               "knife", "plate", "plate"],
        board_budget=(0.30, 0.45)),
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
    kits = {}
    for t in task_names:
        if TASKS[t].get("kit"):
            tray, hand, members = TASKS[t]["kit"]
            kits[tray] = members
            items.setdefault(tray, set()).add(hand)
            uses[tray] = uses.get(tray, 0) + sum(uses.get(m, 0) for m in members)
    return dict(items=items, uses=uses, holders=sorted(holders), board=budget if budget[0] else None, kits=kits)

# the perception task (RoboKudo query type) each item is involved in: the layout must make it achievable (P2)
PERCEIVE = {"board": "inspect", "avocado": "inspect", "lemon": "detect", "tomato": "detect", "egg_carton": "examine",
            "cup": "inspect", "ingredient_tray": "detect", "bread_rack": "examine", "bread_slices": "detect", "butter_dish": "examine", "cheese": "detect",
            "lettuce": "detect", "butter_knife": "detect", "butter_knife_holder": None,
            "knife": "detect", "spoon": "detect", "plate": "examine", "bowl": "examine", "waste_bowl": "detect",
            "knife_holder": None, "spoon_holder": None}
