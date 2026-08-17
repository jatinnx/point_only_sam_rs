"""DLRSD class colours + rendering helpers for segmentation maps.

The palette is derived from the official colour-coded masks
(dlrsd/train_masks/*.png): class ids 1..17 in the 1-channel masks map to
these RGB colours. Our models predict classes 0..16 (remapped), so
``PALETTE_0_16[i] = DLRSD_COLORS[i + 1]``.
"""
import numpy as np

DLRSD_COLORS = {  # class id (1..17) -> RGB
    1: (166, 202, 240),    # airplane
    2: (128, 128, 0),      # bare soil
    3: (0, 0, 128),        # buildings
    4: (255, 0, 0),        # cars
    5: (0, 128, 0),        # chaparral
    6: (128, 0, 0),        # court
    7: (255, 233, 233),    # dock
    8: (160, 160, 164),    # field
    9: (0, 128, 128),      # grass
    10: (90, 87, 255),     # mobile home
    11: (255, 255, 0),     # pavement
    12: (255, 192, 0),     # sand
    13: (0, 0, 255),       # sea
    14: (255, 0, 192),     # ship
    15: (128, 0, 128),     # tanks
    16: (0, 255, 0),       # trees
    17: (0, 255, 255),     # water
}

CLASS_NAMES = {
    1: "airplane", 2: "bare soil", 3: "buildings", 4: "cars", 5: "chaparral",
    6: "court", 7: "dock", 8: "field", 9: "grass", 10: "mobile home",
    11: "pavement", 12: "sand", 13: "sea", 14: "ship", 15: "tanks",
    16: "trees", 17: "water",
}

# index by the model's remapped class 0..16
PALETTE_0_16 = np.asarray([DLRSD_COLORS[c + 1] for c in range(17)], dtype=np.uint8)
# pad with black at index 0 for a 1..17 palette (used for GT masks in raw form)
PALETTE_1_17 = np.zeros((18, 3), dtype=np.uint8)
for c in range(1, 18):
    PALETTE_1_17[c] = DLRSD_COLORS[c]


def colorize(labels, palette=PALETTE_0_16):
    """labels: (H, W) uint8/long class ids -> (H, W, 3) uint8 RGB image."""
    return palette[labels.astype(np.int64) % len(palette)]


def overlay(image_rgb, labels, alpha=0.5, palette=PALETTE_0_16):
    """Semi-transparent colour overlay of labels on an RGB image (0..255)."""
    img = image_rgb.astype(np.float32)
    col = colorize(labels, palette).astype(np.float32)
    return (img * (1 - alpha) + col * alpha).astype(np.uint8)


def make_legend(swatch=40, pad=8, names=None):
    """A simple vertical legend image: colour swatch + class name per class."""
    import cv2
    names = names or CLASS_NAMES
    rows = []
    for c in range(1, 18):
        sw = np.full((swatch, swatch, 3), DLRSD_COLORS[c], dtype=np.uint8)
        label = np.full((swatch, 140, 3), 255, dtype=np.uint8)
        cv2.putText(label, names[c], (6, swatch - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([sw, np.full((swatch, pad, 3), 255, dtype=np.uint8), label]))
    return np.vstack(rows)
