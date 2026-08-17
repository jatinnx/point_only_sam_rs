"""Build the point-only manifests for DLRSD.

The only place dense masks are allowed to touch the training pipeline is HERE,
to generate the point coordinates. After sampling, the dense mask is discarded
from the training manifest entirely (no ``mask`` key; the dataset enforces it).

Outputs (written under this package's data/ dir, absolute paths so cwd never
matters):
  train.json                630 items: image, width, height, points (5/class,
                            classes remapped 1..17 -> 0..16). NO mask key.
  val.json                  1319 items: image, mask, width, height. No points.
  val_masks_remapped/*.png  dense masks remapped 1..17 -> 0..16 at WRITE time
                            (no load-time offset hack anywhere).

Source data (sibling of this repo root):
  dlrsd/train_images/*.png                      (630 images)
  dlrsd/train_1cmasks/*.png                     (630 dense single-channel masks)
  dlrsd/full_test_images/*.png                  (1319 held-out images)
  dlrsd/test_for_compare/full_test_1cmasks/*.png (1319 dense masks)
"""
import json
from pathlib import Path

import cv2
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]   # .../point_only_sam_rs
PROJECT_ROOT = PACKAGE_ROOT.parent                   # repo root (holds dlrsd/)
DATA_DIR = PACKAGE_ROOT / "data"
NUM_CLASSES = 17     # DLRSD class ids 1..17 -> channels 0..16
POINTS_PER_CLASS = 5
SEED = 42
ERODE_KERNEL = 3     # odd size: remove pixels touching a different class (border)
MIN_SEPARATION = 10  # min Euclidean px between same-class points


def _erode_class(mask: np.ndarray, cls: int) -> np.ndarray:
    """Interior pixels of class `cls` only: a pixel survives if every pixel in
    the ERODE_KERNEL x ERODE_KERNEL neighbourhood (clamped at image borders) is
    the same class. This keeps points OFF class boundaries (a boundary pixel
    mixes features from both classes, poisoning prototypes — 16% of the old
    points landed on boundaries, measured)."""
    k = ERODE_KERNEL // 2
    ys, xs = np.where(mask == cls)
    interior = np.zeros(len(ys), dtype=bool)
    h, w = mask.shape
    for i, (y, x) in enumerate(zip(ys, xs)):
        y0, y1 = max(0, y - k), min(h, y + k + 1)
        x0, x1 = max(0, x - k), min(w, x + k + 1)
        interior[i] = bool((mask[y0:y1, x0:x1] == cls).all())
    return np.asarray(ys)[interior], np.asarray(xs)[interior]


def _min_separated(rng: np.random.Generator, cand_yx: np.ndarray, n: int,
                   min_dist: int, tries: int = 32) -> np.ndarray:
    """Pick n candidates with pairwise Euclidean distance >= min_dist.

    Runs the greedy over `tries` random permutations and keeps the one that
    separates the most points (greedy order matters for fragmented classes).
    Falls back to filling remaining slots from leftover candidates (no
    separation guarantee) only when the class cannot physically admit n
    separated interior points — a class must still get its labelled points."""
    best = None
    for _ in range(max(1, tries)):
        order = rng.permutation(len(cand_yx))
        picked = []
        rest = []
        for i in order:
            y, x = cand_yx[i]
            if len(picked) < n and all((y - py) ** 2 + (x - px) ** 2 >= min_dist ** 2
                                       for py, px in picked):
                picked.append((int(y), int(x)))
            else:
                rest.append((int(y), int(x)))
        if best is None or len(picked) > len(best):
            best = (picked, rest)
        if len(best[0]) == n:
            break
    picked, rest = best
    if len(picked) < n:
        picked.extend(rest[: n - len(picked)])
    return np.asarray(picked, dtype=np.int64)


def sample_points(mask: np.ndarray, per_class: int, rng: np.random.Generator):
    """Up to `per_class` (x, y, class) points per class present; labels 0..16.

    Points are sampled from ERODED (interior) pixels only and kept >= MIN_SEPARATION
    px apart per class, so prototypes are built from clean, well-separated features."""
    points = []
    for c in np.unique(mask):
        c = int(c)
        if c < 1 or c > NUM_CLASSES:
            continue
        ys, xs = _erode_class(mask, c)
        n = min(per_class, len(xs))
        if n == 0:
            continue
        yx = _min_separated(rng, np.stack([ys, xs], 1), n, MIN_SEPARATION)
        for y, x in yx:
            points.append([int(x), int(y), c - 1])
    return points

DLRSD = PROJECT_ROOT / "dlrsd"
TRAIN_IMAGES = DLRSD / "train_images"
TRAIN_MASKS = DLRSD / "train_1cmasks"
TEST_IMAGES = DLRSD / "full_test_images"
TEST_MASKS = DLRSD / "test_for_compare" / "full_test_1cmasks"


def build_train():
    images = sorted(TRAIN_IMAGES.glob("*.png"))
    masks = sorted(TRAIN_MASKS.glob("*.png"))
    assert len(images) == len(masks), (len(images), len(masks))
    rows = []
    for i, (img_p, mask_p) in enumerate(zip(images, masks)):
        img = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        rng = np.random.default_rng(SEED + i)
        rows.append({
            "id": img_p.stem,
            "image": str(img_p),
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            # deliberately NO "mask" key — point-only contract
            "points": sample_points(mask, POINTS_PER_CLASS, rng),
        })
    out = DATA_DIR / "train.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"train.json: {len(rows)} items (points only, no masks)")


def build_val():
    images = sorted(TEST_IMAGES.glob("*.png"))
    masks = sorted(TEST_MASKS.glob("*.png"))
    assert len(images) == len(masks), (len(images), len(masks))
    out_dir = DATA_DIR / "val_masks_remapped"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for img_p, mask_p in zip(images, masks):
        img = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        assert mask.min() >= 1 and mask.max() <= NUM_CLASSES, (mask_p, mask.min(), mask.max())
        remapped = (mask.astype(np.int32) - 1).astype(np.uint8)   # 1..17 -> 0..16 at write time
        dst = out_dir / mask_p.name
        cv2.imwrite(str(dst), remapped)
        rows.append({
            "id": img_p.stem,
            "image": str(img_p),
            "mask": str(dst),
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
        })
    out = DATA_DIR / "val.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"val.json: {len(rows)} items; masks remapped 1..17 -> 0..16 -> {out_dir}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_train()
    build_val()


if __name__ == "__main__":
    main()
