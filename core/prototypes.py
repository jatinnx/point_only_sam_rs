"""Class prototypes derived from point annotations.

* ``initialize_from_dataset`` aggregates point features across the ENTIRE
  training set before epoch 1 (the fix for the "first prototype from 5 pixels"
  fragility: 630 images x 5 points/class gives ~3150 features per class).
* ``refine`` cosine-corrects uncertain pixels of a prediction (Chakraborty
  prototype refinement).
* ``update_from_pixels`` feeds gated pseudo pixels into a per-class FIFO
  memory bank (fixed capacity) and EMA-updates the prototypes.
* ``cosine_reg`` aligns the student's features with the prototypes (E4).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque


class PrototypeBank:
    def __init__(self, num_classes: int, feat_dim: int, ema: float = 0.95, patch: int = 3,
                 image_size: int = 256, device: str = "cuda", bank_capacity: int = 512,
                 sim_threshold: float = 0.30):
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.ema = ema
        self.patch = patch
        self.image_size = image_size
        self.device = device
        self.sim_threshold = sim_threshold
        self.prototypes = torch.zeros(num_classes, feat_dim, device=device)
        self.initialized = torch.zeros(num_classes, dtype=torch.bool, device=device)
        # per-class FIFO memory bank of L2-normalized features
        self.bank = {c: deque(maxlen=bank_capacity) for c in range(num_classes)}

    # ------------------------------------------------------------------ #
    #  point feature extraction                                          #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _point_features(self, feat: torch.Tensor, points: torch.Tensor):
        """Patch-pooled, L2-normalized features at each labelled point."""
        b, d, h, w = feat.shape
        k = max(1, self.patch // 2)
        pooled = F.avg_pool2d(feat, kernel_size=self.patch, stride=1, padding=k)
        rows = []
        for x, y, c in points.detach().cpu().tolist():
            if int(c) < 0 or int(c) >= self.num_classes:
                continue
            fx = float(x) * (w / float(self.image_size))
            fy = float(y) * (h / float(self.image_size))
            gx = (fx / max(1.0, (w - 1))) * 2.0 - 1.0
            gy = (fy / max(1.0, (h - 1))) * 2.0 - 1.0
            grid = torch.tensor([[[[gx, gy]]]], device=feat.device, dtype=feat.dtype)
            z = F.grid_sample(pooled, grid, mode="bilinear", align_corners=True)[0, :, 0, 0]
            rows.append((int(c), z))
        return rows

    # ------------------------------------------------------------------ #
    #  whole-training-set initialisation                                 #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def initialize_from_dataset(self, model, items, image_size: int, device: str):
        """Aggregate point features over ALL training images -> one robust
        prototype per class. Runs once, before epoch 1."""
        sums = torch.zeros(self.num_classes, self.feat_dim, device=device)
        counts = torch.zeros(self.num_classes, device=device)
        n_imgs = 0
        for item in items:
            image = _load_image(item["image"], image_size, device)
            points = torch.tensor(_scale_points(item.get("points", []), item, image_size),
                                  dtype=torch.float32, device=device)
            if len(points) == 0:
                continue
            feat = model.encode(image)          # one encoder call per image
            for cls, z in self._point_features(feat, points):
                sums[cls] += z
                counts[cls] += 1
            n_imgs += 1
        for c in range(self.num_classes):
            if counts[c] > 0:
                self.prototypes[c] = F.normalize(sums[c] / counts[c], dim=0)
                self.initialized[c] = True
        print(f"[prototypes] initialised {int(counts.gt(0).sum())}/{self.num_classes} "
              f"classes from {int(counts.sum())} labelled points over {n_imgs} images")

    # ------------------------------------------------------------------ #
    #  cosine machinery                                                  #
    # ------------------------------------------------------------------ #
    def logits(self, feat: torch.Tensor) -> torch.Tensor:
        """Cosine similarity of every pixel feature to every class prototype."""
        p = F.normalize(self.prototypes, dim=1)
        z = F.normalize(feat, dim=1)
        return torch.einsum("bdhw,cd->bchw", z, p)

    def refine(self, semantic_logits: torch.Tensor, feat: torch.Tensor,
               margin: float = 0.05, strength: float = 1.0) -> torch.Tensor:
        """Correct uncertain pixels whose prototype evidence is strong
        (top-2 cosine margin). Adds prototype logits into the semantic logits
        on those pixels only."""
        if not self.initialized.any():
            return semantic_logits
        sims = self.logits(feat)
        sims = F.interpolate(sims, size=semantic_logits.shape[-2:], mode="bilinear",
                             align_corners=False)
        top2 = sims.topk(k=min(2, sims.shape[1]), dim=1).values
        strong = (top2[:, 0] - top2[:, 1]) > margin
        return semantic_logits + strength * sims * strong.unsqueeze(1)

    def prototype_confidence(self, feat: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Per-pixel prototype evidence: cosine similarity of each pixel to the
        prototype of its (fused) predicted class, mapped to [0, 1].

        Pixels whose predicted class has NO initialised prototype get 0.0 (no
        evidence), not 0.5 — otherwise the confidence gate would let everything
        through before prototypes exist."""
        b, d, h, w = feat.shape
        z = F.normalize(feat, dim=1)
        p = F.normalize(self.prototypes, dim=1)            # (C, D)
        sims = torch.einsum("bdhw,cd->bchw", z, p)         # (B, C, H, W)
        lab = labels
        if lab.shape[-2:] != (h, w):
            lab = F.interpolate(lab.float().unsqueeze(1), size=(h, w),
                                mode="nearest").long()[:, 0]
        lab = lab.clamp(0, self.num_classes - 1)
        conf = sims.gather(1, lab.unsqueeze(1))[:, 0]      # (B, H, W)
        conf = (conf + 1.0) / 2.0                          # [-1, 1] -> [0, 1]
        uninit = ~self.initialized[lab]                    # per-pixel "no evidence"
        conf = conf * uninit.logical_not().float()
        return conf

    # ------------------------------------------------------------------ #
    #  memory bank growth (E4)                                            #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def update_from_pixels(self, feat: torch.Tensor, labels: torch.Tensor,
                           conf_map: torch.Tensor, valid: torch.Tensor,
                           conf_threshold: float, sim_threshold: float,
                           max_pixels_per_class: int = 256):
        """Enqueue gated pseudo pixels into the FIFO bank and EMA the prototypes."""
        b, d, h, w = feat.shape
        if labels.shape[-2:] != (h, w):
            labels = F.interpolate(labels.float().unsqueeze(1), size=(h, w),
                                   mode="nearest").long()[:, 0]
            conf_map = F.interpolate(conf_map.unsqueeze(1), size=(h, w),
                                     mode="bilinear", align_corners=False)[:, 0]
            valid = F.interpolate(valid.float().unsqueeze(1), size=(h, w),
                                  mode="nearest").bool()[:, 0]
        feat_flat = F.normalize(feat[0].permute(1, 2, 0).reshape(-1, d), dim=1)
        labels_flat = labels[0].reshape(-1)
        conf_flat = conf_map[0].reshape(-1)
        valid_flat = valid[0].reshape(-1)
        proto = F.normalize(self.prototypes, dim=1)
        for cls in range(self.num_classes):
            if not self.initialized[cls]:
                continue
            idx = torch.where((labels_flat == cls) & valid_flat &
                              (conf_flat >= conf_threshold))[0]
            if idx.numel() == 0:
                continue
            z = feat_flat[idx]
            sims = (z @ proto[cls]).clamp(-1, 1)
            z = z[sims >= sim_threshold]
            if z.numel() == 0:
                continue
            if z.shape[0] > max_pixels_per_class:
                z = z[torch.randperm(z.shape[0], device=z.device)[:max_pixels_per_class]]
            for vec in z.tolist():
                self.bank[cls].append(torch.tensor(vec, device=self.device))
            if self.bank[cls]:
                bank_mean = F.normalize(torch.stack(list(self.bank[cls])).mean(0), dim=0)
                self.prototypes[cls] = F.normalize(
                    self.ema * self.prototypes[cls] + (1 - self.ema) * bank_mean, dim=0)

    # ------------------------------------------------------------------ #
    #  engagement diagnostics (E2)                                        #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def engagement_stats(self, feat: torch.Tensor, margin: float = 0.05,
                         logits_size=None) -> dict:
        """How much is the prototype mechanism actually touching? Returns the
        fraction of pixels with strong prototype evidence (top-2 cosine margin)
        and the mean top-1 cosine similarity. Lets E2's log answer "is the
        prototype term doing anything" instead of printing gate_px 0 forever."""
        if not self.initialized.any():
            return {"strong_frac": 0.0, "mean_top1": 0.0}
        sims = self.logits(feat)
        if logits_size is not None and sims.shape[-2:] != tuple(logits_size):
            sims = F.interpolate(sims, size=logits_size, mode="bilinear",
                                 align_corners=False)
        top2 = sims.topk(k=min(2, sims.shape[1]), dim=1).values
        strong = (top2[:, 0] - top2[:, 1]) > margin
        return {
            "strong_frac": float(strong.float().mean()),
            "mean_top1": float(top2[:, 0].mean()),
        }

    # ------------------------------------------------------------------ #
    #  regularisation losses (E2, E4)                                     #
    # ------------------------------------------------------------------ #
    def refine_consistency(self, semantic_logits: torch.Tensor, feat: torch.Tensor,
                           margin: float = 0.05, strength: float = 1.0) -> torch.Tensor:
        """E2: distill the model toward its own prototype-refined prediction on
        pixels where prototype evidence is strong."""
        if not self.initialized.any():
            return semantic_logits.sum() * 0.0
        sims = self.logits(feat)
        sims = F.interpolate(sims, size=semantic_logits.shape[-2:], mode="bilinear",
                             align_corners=False)
        top2 = sims.topk(k=min(2, sims.shape[1]), dim=1).values
        strong = ((top2[:, 0] - top2[:, 1]) > margin).unsqueeze(1)
        refined = semantic_logits + strength * sims * strong.float()
        target = torch.softmax(refined.detach(), 1)
        kl = F.kl_div(F.log_softmax(semantic_logits, 1), target,
                      reduction="none").sum(1)
        if strong.any():
            return kl[strong[:, 0]].mean()
        return semantic_logits.sum() * 0.0

    def cosine_reg(self, feat: torch.Tensor, labels: torch.Tensor,
                   conf_map: torch.Tensor, valid: torch.Tensor,
                   threshold: float) -> torch.Tensor:
        """E4: align the mean student feature of confident pseudo pixels with
        the (detached) class prototype."""
        b, d, h, w = feat.shape
        if labels.shape[-2:] != (h, w):
            labels = F.interpolate(labels.float().unsqueeze(1), size=(h, w),
                                   mode="nearest").long()[:, 0]
            conf_map = F.interpolate(conf_map.unsqueeze(1), size=(h, w),
                                     mode="bilinear", align_corners=False)[:, 0]
            valid = F.interpolate(valid.float().unsqueeze(1), size=(h, w),
                                  mode="nearest").bool()[:, 0]
        z = feat[0].permute(1, 2, 0).reshape(-1, d)
        y = labels[0].reshape(-1)
        c = conf_map[0].reshape(-1)
        v = valid[0].reshape(-1)
        losses = []
        for cls in range(self.num_classes):
            if not self.initialized[cls]:
                continue
            idx = torch.where((y == cls) & v & (c >= threshold))[0]
            if idx.numel() < 2:
                continue
            zp = F.normalize(z[idx].mean(0), dim=0)
            ref = F.normalize(self.prototypes[cls].detach(), dim=0)
            losses.append(1.0 - torch.sum(zp * ref))
        if not losses:
            return feat.sum() * 0.0
        return torch.stack(losses).mean()


def _load_image(path: str, image_size: int, device: str) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0


def _scale_points(points, item, image_size: int):
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3).copy()
    if len(pts):
        pts[:, 0] *= image_size / item.get("width", image_size)
        pts[:, 1] *= image_size / item.get("height", image_size)
    return pts
