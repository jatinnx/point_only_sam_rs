"""Per-image & per-class comparison: E1@10 vs E2@10 (and E1@50 for reference).

Validates decoding against the eval logs' aggregate mIoU, then ranks images by
E2-E1 delta to show where E2's outputs are worse/better.
"""
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path("/home/cse-sdpl/Downloads/point_only_semseg")
sys_path = BASE / "point_only_sam_rs"
import sys
sys.path.insert(0, str(sys_path))
from core.colors import PALETTE_0_16  # (17,3) RGB

PREDS = {
    "E1@10": BASE / "point_only_sam_rs/runs/predictions/E1_ep10",
    "E2@10": BASE / "point_only_sam_rs/runs/predictions/E2_ep10",
    "E1@50": BASE / "point_only_sam_rs/runs/predictions/E1_ep50",
}
GT_DIR = BASE / "point_only_sam_rs/data/val_masks_remapped"

# decode lookup: cv2 reads BGR; palette is RGB -> key = (b<<16)|(g<<8)|r
LUT = np.zeros(1 << 24, dtype=np.int16)
for c in range(17):
    r, g, b = [int(x) for x in PALETTE_0_16[c]]
    LUT[(b << 16) | (g << 8) | r] = c

def load_pred(path):
    img = cv2.imread(str(path))
    flat = img.reshape(-1, 3)
    keys = (flat[:, 0].astype(np.int64) << 16) | (flat[:, 1].astype(np.int64) << 8) | flat[:, 2].astype(np.int64)
    return LUT[keys].reshape(img.shape[:2])

def load_gt(path):
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

def confusion(pred, gt, n=17):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (gt.ravel().astype(np.int64), pred.ravel().astype(np.int64)), 1)
    return cm

def iou_from_cm(cm):
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - inter
    return inter / np.where(union == 0, np.nan, union)

ids = sorted(p.stem for p in GT_DIR.glob("*.png"))
print(f"{len(ids)} test images")

gt_all = {i: load_gt(GT_DIR / f"{i}.png") for i in ids}
pred_all = {m: {i: load_pred(d / f"{i}.png") for i in ids} for m, d in PREDS.items()}

# ---- validate: aggregate per-class IoU from global confusion ----
for m, pd in pred_all.items():
    cm = sum((confusion(pd[i], gt_all[i]) for i in ids), np.zeros((17, 17), dtype=np.int64))
    ious = iou_from_cm(cm)
    print(f"{m}: mIoU={np.nanmean(ious):.4f}  PA="
          f"{(np.diag(cm).sum()/cm.sum()):.4f}  per_class="
          f"{[round(v,4) for v in ious]}")

# ---- per-image mIoU ----
def img_iou(pred, gt):
    cm = confusion(pred, gt)
    ious = iou_from_cm(cm)
    return float(np.nanmean(ious))

rows = []
for i in ids:
    rows.append((i, img_iou(pred_all["E1@10"][i], gt_all[i]),
                    img_iou(pred_all["E2@10"][i], gt_all[i]),
                    img_iou(pred_all["E1@50"][i], gt_all[i])))
rows.sort(key=lambda r: r[2] - r[1])  # by E2@10 - E1@10

print("\n=== WORST 25 (E2@10 much worse than E1@10) ===")
print(f"{'id':<16}{'E1@10':>8}{'E2@10':>8}{'E1@50':>8}{'ΔE2-E1':>9}")
for i, a, b, c50 in rows[:25]:
    print(f"{i:<16}{a:>8.4f}{b:>8.4f}{c50:>8.4f}{b-a:>+9.4f}")

print("\n=== BEST 25 (E2@10 better) ===")
for i, a, b, c50 in rows[-25:][::-1]:
    print(f"{i:<16}{a:>8.4f}{b:>8.4f}{c50:>8.4f}{b-a:>+9.4f}")

print("\n=== summary ===")
arr = np.array([(a, b) for _, a, b, _ in rows])
print(f"mean per-image IoU  E1@10={arr[:,0].mean():.4f}  E2@10={arr[:,1].mean():.4f}")
print(f"images where E2 worse : {(arr[:,1] < arr[:,0]).sum()}  ({100*(arr[:,1]<arr[:,0]).mean():.1f}%)")
print(f"images where E2 better: {(arr[:,1] > arr[:,0]).sum()}  ({100*(arr[:,1]>arr[:,0]).mean():.1f}%)")
print(f"mean delta: {(arr[:,1]-arr[:,0]).mean():+.4f}  median: {np.median(arr[:,1]-arr[:,0]):+.4f}")
big = arr[:,1] - arr[:,0]
print(f"|delta|>0.05: {(np.abs(big)>0.05).sum()} images;  >0.10: {(np.abs(big)>0.10).sum()}")

np.save(str(BASE / "point_only_sam_rs/runs/report_figs/e2_vs_e1_rows.npy"),
        np.array([(i, a, b, c) for i, a, b, c in rows], dtype=object), allow_pickle=True)
print("\nsaved rows to report_figs/e2_vs_e1_rows.npy")
