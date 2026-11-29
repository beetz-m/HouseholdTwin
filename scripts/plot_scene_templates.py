"""Top views of a scene template for the three GARMI designs: counter, robot at its stance, zones, items, stations,
and the right arm's measured reach (data/garmi_reach_bws.json, collision avoidance on). Writes
data/scene_templates_<template>.png."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cram"))
import scene_templates as ST  # noqa: E402

TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else "CT1_dual_arm_prep"
FRONT, DEPTH, WIDTH, BASE_GAP, BASE_HALF, BASE_DX, Y0 = 2.20, 0.65, 1.40, 0.04, 0.26, -0.15, 2.2
BASE = (FRONT - BASE_GAP - BASE_HALF + BASE_DX, Y0)
ZC = {"work_place": "#cfe3c2", "tool_zone_right": "#f3d9b1", "staging_left": "#cfe0f3", "supply_back": "#eadff2",
      "free_front": "#f2f2f2"}
reach = json.loads((ROOT / "data/garmi_reach_bws.json").read_text())["points"] if (
    ROOT / "data/garmi_reach_bws.json").is_file() else []

fig, axes = plt.subplots(1, 3, figsize=(18, 7.4), sharey=True)
for ax, design in zip(axes, ("hybrid", "toolchanger", "hands")):
    L = ST.layout(TEMPLATE, design)
    wx, wy = L["work"]
    # robot's view: x (away from the robot) upwards, y (left) to the left -> plot (-y, x)
    P = lambda x, y: (-y, x)  # noqa: E731
    ax.add_patch(Rectangle(P(FRONT, Y0 + WIDTH / 2), WIDTH, DEPTH, fc="#d9c7a6", ec="#6b5a3e", lw=1.5, zorder=0))
    ax.text(*P(FRONT + DEPTH - 0.02, Y0 + WIDTH / 2 - 0.02), "counter (oak worktop)", fontsize=8, va="top", color="#6b5a3e")
    for z, ((x0, x1), (y0, y1)) in ST.ZONES.items():
        ax.add_patch(Rectangle(P(wx + x0, wy + y1), y1 - y0, x1 - x0, fc=ZC[z], ec="none", alpha=0.75, zorder=1))
        ax.text(*P(wx + x1 - 0.01, wy + y1 - 0.01), z.replace("_", " "), fontsize=7, va="top", color="#444", zorder=2)
    ok = [(p["x"], p["y"]) for p in reach if p["arm"] == "right" and p["orient"] == "from above" and p["ok"]]
    if ok:
        ax.scatter([-y for x, y in ok], [x for x, y in ok], s=14, c="#b5462f", marker="s", alpha=0.35, zorder=2,
                   label="right arm reaches from above (CA on)")
    pl = L["places"]
    # robot: base, shoulders, head direction
    bx, by = BASE
    ax.add_patch(Rectangle(P(bx - BASE_HALF, by + BASE_HALF), 2 * BASE_HALF, 2 * BASE_HALF, fc="#9aa3ad", ec="#333",
                           zorder=3))
    ax.text(*P(bx, by), f"GARMI\n({design})", ha="center", va="center", fontsize=9, zorder=4)
    for s, lab in ((0.2, "L"), (-0.2, "R")):
        ax.add_patch(Circle(P(bx + 0.08, by + s), 0.035, fc="#555", zorder=4))
        ax.text(*P(bx + 0.08, by + s), lab, color="w", ha="center", va="center", fontsize=8, zorder=5)
    bd, bw, _ = L["board"]["size"]
    ax.add_patch(Rectangle(P(wx - bd / 2, wy + bw / 2), bw, bd, fc="#c49a6c", ec="#5c4128", zorder=3))
    for zn, ((x0, x1), (y0, y1)) in L["board"]["zones"].items():
        ax.add_patch(Rectangle(P(wx + x0, wy + y1), y1 - y0, x1 - x0, fc="none", ec="#5c4128", ls="--", lw=0.8,
                               zorder=4))
        ax.text(*P(wx + x1 - 0.008, wy + y1 - 0.008), zn.replace("_", " "), fontsize=6, va="top", color="#3b2a18",
                zorder=5)
    ax.text(*P(wx - bd / 2 - 0.025, wy), f"board {bw:.2f} x {bd:.2f} m (across x deep)", ha="center", fontsize=7,
            zorder=4)
    if L.get("plate"):
        x, y, _ = pl["plate"]
        ax.add_patch(Circle(P(x, y), L["plate"]["radius"], fc="#f4f4f2", ec="#777", zorder=3))
        ax.text(*P(x, y), "plate", ha="center", va="center", fontsize=7, zorder=4)
    ax.add_patch(Circle(P(wx, wy), 0.034, fc="#3e5a2a", ec="k", zorder=4))
    hs = L["holder"]["size"]
    for name, label in (("knife_holder", "knife on holder"), ("spoon_holder", "spoon on holder")):
        x, y, _ = pl[name]
        ax.add_patch(Rectangle(P(x - hs[0] / 2, y + hs[1] / 2), hs[1], hs[0], fc="#a07a4f", ec="#4a3520", zorder=3))
        ax.text(*P(x, y), label, ha="center", va="center", fontsize=7, rotation=0, zorder=4, color="w")
    x, y, _ = pl["lemon"]
    ax.add_patch(Circle(P(x, y), 0.03, fc="#e6cf2e", ec="k", zorder=3)); ax.text(*P(x + 0.045, y), "lemon", ha="center", fontsize=7)
    x, y, _ = pl["half_aside"]
    ax.add_patch(Rectangle(P(x - 0.045, y + 0.035), 0.07, 0.09, fc="#9fc46a", ec="k", zorder=3))
    ax.text(*P(x - 0.07, y), "half put aside", ha="center", fontsize=7)
    x, y, _ = pl["seed_drop"]
    ax.add_patch(Circle(P(x, y), 0.018, fc="#7a4a26", ec="k", zorder=5)); ax.text(*P(x - 0.035, y), "seed", ha="center", fontsize=7)
    post = L["station"]["post"]
    for t, (x, y) in L["slots"].items():
        ax.add_patch(Rectangle(P(x - post[0] / 2, y + post[1] / 2), post[1], post[0], fc="#6f6f78", ec="k", zorder=3))
        ax.text(*P(x, y), t, ha="center", va="center", fontsize=7, color="w", zorder=4)
    if L["slots"]:
        ax.text(*P(max(x for x, y in L["slots"].values()) + 0.07, min(y for x, y in L["slots"].values())),
                "tool-changer station", fontsize=7, ha="center", color="#333")
    ax.set_title({"hybrid": "Fin Ray (left) + tool changer (right)", "toolchanger": "tool changers on both arms",
                  "hands": "two dexterous hands"}[design], fontsize=11)
    ax.set_xlim(-(Y0 + 0.75), -(Y0 - 0.75)); ax.set_ylim(1.42, 2.90); ax.set_aspect("equal")
    ax.set_xticks([]); ax.grid(False)
axes[0].set_ylabel("distance from the robot (world x, m)")
axes[0].legend(loc="lower left", fontsize=7)
fig.suptitle(f"Scene template {TEMPLATE}: the counter seen from above, robot at the bottom (DESIGN; reach measured "
             f"in the twin, SIMULATION)", fontsize=12)
fig.tight_layout()
out = ROOT / f"data/scene_templates_{TEMPLATE}.png"
fig.savefig(out, dpi=130)
print(out)
