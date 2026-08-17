"""Generate figures for progress_report_02.md.

Run from the repo root:  .venv/bin/python point_only_sam_rs/runs/report_figs/make_report_figs.py
Outputs PNGs next to this script (report_figs/), referenced by the report.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # repo root
PREDS = ROOT / "point_only_sam_rs/runs/predictions"

# ---------------------------------------------------------------- data ----
e1_loss = [1.8424, 1.0852, 0.8193, 0.6651, 0.5895, 0.5150, 0.4867, 0.4544, 0.4089, 0.3919,
           0.3723, 0.3430, 0.3345, 0.3177, 0.3086, 0.2872, 0.2836, 0.2674, 0.2594, 0.2409,
           0.2471, 0.2246, 0.2177, 0.2227, 0.2001, 0.1901, 0.1847, 0.1825, 0.1710, 0.1781,
           0.1570, 0.1570, 0.1476, 0.1413, 0.1420, 0.1310, 0.1293, 0.1272, 0.1133, 0.1098,
           0.1168, 0.1126, 0.1038, 0.1051, 0.0918, 0.0958, 0.0932, 0.0908, 0.0881, 0.0814]
e2_loss = [1.8405, 1.0841, 0.8182, 0.6648, 0.5904]

miou = {"E1 @ ep 5": 0.4627, "E1 @ ep 10": 0.5105, "E1 @ ep 50": 0.5188}
CHAKRAVORTY = 0.6486

classes = ["airplane", "bare soil", "buildings", "cars", "chaparral", "court", "dock",
           "field", "grass", "mobile home", "pavement", "sand", "sea", "ship", "tanks",
           "trees", "water"]
per_class_ep10 = [0.4629, 0.3143, 0.5094, 0.5767, 0.6026, 0.6912, 0.4243, 0.2401,
                  0.5388, 0.2952, 0.6907, 0.3391, 0.6346, 0.5951, 0.6227, 0.4721, 0.6692]
per_class_ep50 = [0.534, 0.349, 0.4288, 0.5597, 0.6052, 0.7118, 0.5364, 0.1338,
                  0.5533, 0.3592, 0.6953, 0.3045, 0.5591, 0.6188, 0.6898, 0.4732, 0.707]

# ------------------------------------------------------------- figure 1 ----
# E1 training loss (50 epochs) with E2 overlay (5 epochs so far)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(range(1, 51), e1_loss, "-o", ms=3, lw=1.6, color="#1f77b4",
        label="E1 (point CE only) — 50 epochs")
ax.plot(range(1, len(e2_loss) + 1), e2_loss, "-o", ms=6, lw=1.8, color="#d62728",
        label="E2 (+ prototypes) — so far")
ax.set_xlabel("Epoch"); ax.set_ylabel("Mean training loss")
ax.set_title("Training loss: E1 vs E2 (E2 ≈ E1 in magnitude — the prototype term\n"
             "changes where the model commits, not the total loss size)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "e1_e2_loss.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------- figure 2 ----
# mIoU progression vs Chakravorty reference
fig, ax = plt.subplots(figsize=(7, 4.2))
epochs = ["E1 ep 5", "E1 ep 10", "E1 ep 50 (final)"]
vals = [miou["E1 @ ep 5"], miou["E1 @ ep 10"], miou["E1 @ ep 50"]]
bars = ax.bar(epochs, vals, width=0.55, color=["#9ecae1", "#6baed6", "#1f77b4"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=10)
ax.axhline(CHAKRAVORTY, ls="--", color="#d62728", lw=1.5,
           label="Chakravorty mixed-supervision: 0.6486")
ax.text(1.72, CHAKRAVORTY + 0.008, "Chakravorty et al.\n(mixed: 9% dense + points)",
        fontsize=8, color="#d62728", ha="right")
ax.set_ylim(0, 0.75); ax.set_ylabel("mIoU (full 1,319-image test set)")
ax.set_title("E1 point-only baseline vs the mixed-supervision reference\n"
             "(zero dense masks used in training)")
ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "e1_miou_progression.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------- figure 3 ----
# Per-class IoU, ep10 vs ep50
order = np.argsort(per_class_ep50)[::-1]
x = np.arange(len(classes))
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.bar(x - 0.2, np.array(per_class_ep10)[order], width=0.4, label="E1 ep 10", color="#9ecae1")
ax.bar(x + 0.2, np.array(per_class_ep50)[order], width=0.4, label="E1 ep 50 (final)", color="#1f77b4")
ax.set_xticks(x)
ax.set_xticklabels([classes[i] for i in order], rotation=45, ha="right", fontsize=9)
ax.set_ylabel("IoU"); ax.set_ylim(0, 0.8)
ax.set_title("Per-class IoU, E1 (sorted by final IoU) — weakest classes are the\n"
             "spectrally-confused / low-frequency ones E2+ target")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "per_class_iou.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------- figure 4 ----
# Scene comparison: original / GT / E1@5 / E1@10 / E1@50
scenes = ["beach_1193", "airpl_833", "tenni_1033", "agric_1962"]
titles = ["beach_1193  (sand/sea/water — solved)", "airpl_833  (airplane/cars — salient objects)",
          "tenni_1033  (court/grass — boundary bleed)", "agric_1962  (field — hardest class)"]
cols = ["Original", "Ground truth", "E1 @ ep5", "E1 @ ep10", "E1 @ ep50"]

from PIL import Image

def load(p):
    return Image.open(p).convert("RGB")

fig, axes = plt.subplots(len(scenes), len(cols), figsize=(12, 9.5))
for r, (scene, title) in enumerate(zip(scenes, titles)):
    orig = load(ROOT / f"dlrsd/full_test_images/{scene}.png")
    axes[r][0].imshow(orig)
    # column 1 = ground truth (identical across ep dirs; take it from E1_ep50)
    axes[r][1].imshow(load(PREDS / "E1_ep50" / f"{scene}_gt.png"))
    # columns 2-4 = predictions from E1 @ ep5 / ep10 / ep50
    for c, ep in enumerate(["5", "10", "50"], start=2):
        axes[r][c].imshow(load(PREDS / f"E1_ep{ep}" / f"{scene}.png"))
    for c in range(len(cols)):
        axes[r][c].set_xticks([]); axes[r][c].set_yticks([])
        if r == 0:
            axes[r][c].set_title(cols[c], fontsize=11)
        if c == 0:
            axes[r][c].set_ylabel(title, fontsize=9, rotation=90, labelpad=30)
fig.suptitle("Qualitative progress of E1 across training (held-out test scenes)",
             fontsize=13, y=0.995)
fig.tight_layout()
fig.savefig(HERE / "scene_comparison.png", dpi=150, bbox_inches="tight"); plt.close(fig)

print("figures written to", HERE)
for f in sorted(HERE.glob("*.png")):
    print("  ", f.name)
