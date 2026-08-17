"""Render the weak labels as REAL images (not just JSON).

Reads a point manifest (default: the new codebase's data/train.json, 630 images,
5 points/class) and writes three per-image artifacts:

  <out>/train_point_masks/<id>.png      coloured point mask on black background
  <out>/train_point_overlays/<id>.png   original image + coloured point dots
  <out>/train_point_1cmasks/<id>.png    1-channel: 255 = unlabelled, 0..16 = class
  <out>/legend.png                      colour legend (class name + swatch)

Point coords are in original image pixels (manifest stores them unscaled; DLRSD
images are 256x256). Dot colour uses the official DLRSD palette
(core/colors.py, PALETTE_0_16 indexed by the model's remapped class 0..16).

Usage:
  .venv/bin/python point_only_sam_rs/data/make_point_images.py
  # optional: --manifest <json> --out-dir <dir> --radius 3
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.colors import PALETTE_0_16, make_legend

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PACKAGE_ROOT / "data" / "train.json"
DEFAULT_OUT = PACKAGE_ROOT / "data"


def _draw_points(base: np.ndarray, points, radius: int, outline: bool) -> np.ndarray:
    """Draw filled class-coloured dots on a copy of `base` (H, W, 3) uint8."""
    out = base.copy()
    for x, y, c in points:
        c = int(c)
        if c < 0 or c >= len(PALETTE_0_16):
            continue
        color = tuple(int(v) for v in PALETTE_0_16[c])
        cv2.circle(out, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
        if outline:
            cv2.circle(out, (int(x), int(y)), radius, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def render_item(item: dict, out_dir: Path, radius: int):
    img = cv2.imread(item["image"], cv2.IMREAD_COLOR)   # BGR
    if img is None:
        raise FileNotFoundError(item["image"])
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    points = [(float(p[0]), float(p[1]), int(p[2])) for p in item.get("points", [])]

    # 1) coloured point mask on black background
    mask = _draw_points(np.zeros_like(img_rgb), points, radius, outline=False)
    cv2.imwrite(str(out_dir / "train_point_masks" / f"{item['id']}.png"),
                cv2.cvtColor(mask, cv2.COLOR_RGB2BGR))

    # 2) overlay on the original image
    overlay = _draw_points(img_rgb, points, radius, outline=True)
    cv2.imwrite(str(out_dir / "train_point_overlays" / f"{item['id']}.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # 3) 1-channel point mask: 255 = unlabelled, class id 0..16 at point pixels
    h, w = img.shape[:2]
    one = np.full((h, w), 255, dtype=np.uint8)
    for x, y, c in points:
        if 0 <= c < 17:
            one[int(y), int(x)] = c
    cv2.imwrite(str(out_dir / "train_point_1cmasks" / f"{item['id']}.png"), one)


def main():
    parser = argparse.ArgumentParser(description="Render point-label images from a manifest")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--radius", type=int, default=3, help="dot radius in px")
    args = parser.parse_args()

    items = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out_dir)
    for sub in ("train_point_masks", "train_point_overlays", "train_point_1cmasks"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    n_pts = 0
    for it in items:
        render_item(it, out_dir, args.radius)
        n_pts += len(it.get("points", []))
    (out_dir / "legend.png").write_bytes(cv2.imencode(".png", make_legend())[1].tobytes())
    print(f"rendered {len(items)} images ({n_pts} points) into {out_dir}/"
          f"train_point_masks, train_point_overlays, train_point_1cmasks + legend.png")


if __name__ == "__main__":
    main()
