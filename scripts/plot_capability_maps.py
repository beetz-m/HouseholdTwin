"""Top views of the perceivability map (and, when present, the reachability maps) at item heights on a counter.
    python3 scripts/plot_capability_maps.py [LIFT] [COUNTER_TOP]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
LIFT = (sys.argv[1] if len(sys.argv) > 1 else "MID").lower()
TOP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.90
C = ROOT / "data/capability"
per = json.loads((C / f"perceive_{LIFT}.json").read_text())
reach = {a: json.loads((C / f"reach_{a}_{LIFT}.json").read_text()) for a in ("right", "left")
         if (C / f"reach_{a}_{LIFT}.json").is_file()}
zs = np.array(per["zs"])
zsel = [float(zs[np.argmin(abs(zs - (TOP + d)))]) for d in (0.03, 0.08)]
panels = [("perceive", z) for z in zsel] + [(a, zsel[0]) for a in reach]
fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.6), squeeze=False)
P = lambda x, y: (-y, x)  # noqa: E731
LEV = {"not visible": "#d9d9d9", "detect": "#c6dbef", "examine": "#6baed6", "inspect": "#08519c"}
for ax, (kind, z) in zip(axes[0], panels):
    F = per["front_x"]
    ax.add_patch(Rectangle(P(F, 2.2 + 0.7), 1.4, 0.65, fc="none", ec="#6b5a3e", lw=1.5, zorder=3))
    ax.add_patch(Rectangle(P(2.4 - 0.16, 2.2 + 0.24), 0.48, 0.32, fc="none", ec="#5c4128", ls="--", lw=1, zorder=3))
    ax.text(*P(2.4 + 0.18, 2.2), "board (CT1)", ha="center", fontsize=7, color="#5c4128", zorder=4)
    if kind == "perceive":
        for v in per["voxels"]:
            if abs(v["z"] - z) > 1e-6:
                continue
            lv = "inspect" if v["inspect"] else "examine" if v["examine"] else "detect" if v["detect"] else "not visible"
            ax.add_patch(Rectangle(P(v["x"] - 0.025, v["y"] + 0.025), 0.05, 0.05, fc=LEV[lv], ec="w", lw=0.3))
        for k, c in LEV.items():
            ax.add_patch(Rectangle((0, 0), 0, 0, fc=c, label=k))
        ax.legend(loc="lower left", fontsize=7)
        ax.set_title(f"perceivability at {z - TOP:+.2f} m above a {TOP:.2f} m counter\n(lift {LIFT.upper()}, best head "
                     f"pose per point)", fontsize=9)
    else:
        R = reach[kind]
        for v in R["voxels"]:
            if abs(v["z"] - z) > 1e-6:
                continue
            ax.add_patch(Rectangle(P(v["x"] - 0.025, v["y"] + 0.025), 0.05, 0.05,
                                   fc=plt.cm.viridis(v["index"]) if v["index"] > 0 else "#d9d9d9", ec="w", lw=0.3))
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
        fig.colorbar(sm, ax=ax, fraction=0.04, label="reachability index (share of 17 approach directions)")
        ax.set_title(f"{kind} arm reachability at {z - TOP:+.2f} m above a {TOP:.2f} m counter\n(lift {LIFT.upper()}, "
                     f"kinematic, one IK seed: lower bound)", fontsize=9)
    ax.add_patch(Rectangle(P(F - 0.56, 2.2 + 0.26), 0.52, 0.52, fc="#9aa3ad", ec="#333", zorder=3))
    ax.text(*P(F - 0.3, 2.2), "GARMI", ha="center", va="center", fontsize=8, zorder=4)
    ax.set_xlim(-2.95, -1.45); ax.set_ylim(F - 0.6, F + 0.7); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Capability maps of GARMI at the counter (SIMULATION; camera resolution and depth noise ILLUSTRATIVE)",
             fontsize=10)
fig.tight_layout()
out = ROOT / f"data/capability/maps_{LIFT}_top{int(round(TOP * 100)):03d}.png"
fig.savefig(out, dpi=120)
print(out)
