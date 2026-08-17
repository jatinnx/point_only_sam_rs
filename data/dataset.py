"""Dataset for the point-only framework.

Contract: the **training** manifest must contain no ``mask`` key — enforced in
the constructor so a leak fails fast. Dense masks appear only in validation
manifests (already remapped to 0..16 at write time by make_manifests.py).
"""
import json
import random
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PairAugment:
    """Weak/strong augmentation pair for teacher (weak) / student (strong)."""

    def __init__(self, image_size: int, weak_brightness: float, strong_brightness: float,
                 strong_contrast: float, strong_noise_std: float):
        self.image_size = image_size
        self.weak_brightness = weak_brightness
        self.strong_brightness = strong_brightness
        self.strong_contrast = strong_contrast
        self.strong_noise_std = strong_noise_std

    def _geom(self, image: np.ndarray, points: np.ndarray, hflip: bool, vflip: bool, rot: int):
        h, w = image.shape[:2]
        if hflip:
            image = image[:, ::-1].copy()
            if len(points):
                points[:, 0] = (w - 1) - points[:, 0]
        if vflip:
            image = image[::-1, :].copy()
            if len(points):
                points[:, 1] = (h - 1) - points[:, 1]
        for _ in range(int(rot) % 4):
            image = np.rot90(image, 1).copy()
            if len(points):
                old_x = points[:, 0].copy()
                old_y = points[:, 1].copy()
                points[:, 0] = old_y
                points[:, 1] = (w - 1) - old_x
                h, w = w, h
        return image, points

    def _color(self, image: np.ndarray, brightness: float, contrast: float, noise_std: float):
        x = image.astype(np.float32) / 255.0
        if brightness > 0:
            x = x + random.uniform(-brightness, brightness)
        if contrast > 0:
            c = random.uniform(1.0 - contrast, 1.0 + contrast)
            x = (x - 0.5) * c + 0.5
        if noise_std > 0:
            x = x + np.random.normal(0.0, noise_std, x.shape).astype(np.float32)
        x = np.clip(x, 0.0, 1.0)
        return (x * 255.0).astype(np.uint8)

    def __call__(self, image: np.ndarray, points: np.ndarray):
        hflip = random.random() < 0.5
        vflip = random.random() < 0.5
        rot = random.randint(0, 3)
        p = points.copy().astype(np.float32)
        weak, p = self._geom(image.copy(), p, hflip, vflip, rot)
        strong = weak.copy()
        weak = self._color(weak, self.weak_brightness, 0.0, 0.0)
        strong = self._color(strong, self.strong_brightness, self.strong_contrast, self.strong_noise_std)
        return weak, strong, p


def _read_image(path: str, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    return image


class PointOnlyDataset(Dataset):
    def __init__(self, manifest: str, image_size: int, training: bool, augment: PairAugment = None):
        self.items = json.loads(Path(manifest).read_text())
        self.image_size = image_size
        self.training = training
        self.augment = augment
        if training:
            leaked = [it.get("id") for it in self.items if "mask" in it]
            if leaked:
                raise ValueError(
                    f"training manifest {manifest} contains dense masks for {len(leaked)} "
                    f"items (e.g. {leaked[0]}). Point-only contract violated.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        item = self.items[idx]
        image = _read_image(item["image"], self.image_size)
        points = np.asarray(item.get("points", []), dtype=np.float32).reshape(-1, 3)
        if len(points):
            points[:, 0] = points[:, 0] * (self.image_size / item.get("width", self.image_size))
            points[:, 1] = points[:, 1] * (self.image_size / item.get("height", self.image_size))
        if self.training and self.augment is not None:
            weak, strong, points = self.augment(image, points)
        else:
            weak, strong = image, image.copy()

        out = {
            "image_weak": torch.from_numpy(weak).permute(2, 0, 1).float() / 255.0,
            "image_strong": torch.from_numpy(strong).permute(2, 0, 1).float() / 255.0,
            "points": torch.from_numpy(points).float(),
            "image_id": item.get("id", str(idx)),
        }
        if not self.training and item.get("mask"):
            mask = cv2.imread(item["mask"], cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(item["mask"])
            mask = cv2.resize(mask, (self.image_size, self.image_size),
                              interpolation=cv2.INTER_NEAREST)
            out["mask"] = torch.from_numpy(mask).long()
        return out


def collate_points(batch: List[Dict]) -> Dict:
    out = {
        "image_weak": torch.stack([x["image_weak"] for x in batch]),
        "image_strong": torch.stack([x["image_strong"] for x in batch]),
        "points": [x["points"] for x in batch],
        "image_id": [x["image_id"] for x in batch],
    }
    if "mask" in batch[0]:
        out["mask"] = torch.stack([x["mask"] for x in batch])
    return out
