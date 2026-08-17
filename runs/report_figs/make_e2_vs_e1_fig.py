"""Side-by-side: E1@10 vs E2@10 on representative images.

Worst images (E2 collapses) + best images (E2 helps), original / GT / E1 / E2.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/home/cse-sdpl/Downloads/point_only_semseg")
sys.path.insert(0, str(BASE / "point_only_sam_rs"))
from core.colors import PALETTE_0_16

GT = BASE / "point_only_sam_rs/data/val_masks_remapped"
P1 = BASE / "point_only_sam_rs/runs/predictions/E1_ep10"
P2 = BASE / "point_only_sam_rs/runs/predictions/E2_ep10"
OUT = BASE / "point_only_sam_rs/runs/report_figs/e2_vs_e1_scenes.png"

WORST = ["beach_1154", "beach_1189", "golfc_32", "harbo_489"]
BEST = ["beach_1197", "chapa_1749"]
NAMES = WORST + BEST
COLS = ["Original", "GT", "E1 @ ep10", "E2 @ ep10"]
ROWS = ["worst: " + n for n in WORST] + ["best: " + n for n in BEST]

import json
full = json.load(open(BASE / "point_only_sam_rs/data/val.json"))
byid = {e["id"]: e for e in full}

def colorize_gt(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return PALETTE_0_16[m]

def load_pred(path):
    img = cv2.imread(str(path))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(len(NAMES), len(COLS), figsize=(3.4 * len(COLS), 3.0 * len(NAMES)))
for r, name in enumerate(NAMES):
    e = byid[name]
    img = cv2.imread(e["image"])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    panels = [img, colorize_gt(GT / f"{name}.png"),
              load_pred(P1 / f"{name}.png"), load_pred(P2 / f"{name}.png")]
    for c, panel in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(panel)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(COLS[c], fontsize=11)
        if c == 0:
            ax.set_ylabel(ROWS[r], fontsize=10, rotation=0, labelpad=70,
                          va="center")
fig.suptitle("E1@10 vs E2@10 — worst (E2 collapses) and best (E2 helps) images\n"
             "E2 hallucinates phantom classes (buildings, bare soil, field) in coast scenes",
             fontsize=13, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT, dpi=130)
print("saved", OUT)
