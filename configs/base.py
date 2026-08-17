"""Base experiment configuration for the point-only SAM framework.

Every experiment (E1..E8) is one Python file in this directory that derives from
this dataclass (usually via ``dataclasses.replace`` of the previous experiment's
CONFIG), so the diff between two experiments is exactly the flags that changed.

Central invariant: **no dense masks anywhere in the training split**. The training
manifest has no ``mask`` key (enforced by the dataset), and this codebase contains
no dense cross-entropy loss at all.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> str:
    """Resolve a path so the caller's cwd never matters.

    Absolute paths pass through. Relative paths are anchored to the package
    root, EXCEPT when an identical path exists relative to the cwd (so CLI
    args like ``--save-dir point_only_sam_rs/runs/smoke`` still work). Fresh
    (not-yet-created) relative paths default to the package root, which is
    where checkpoints/logs are meant to live."""
    if os.path.isabs(path):
        return path
    pkg_cand = PACKAGE_ROOT / path
    if pkg_cand.exists():
        return str(pkg_cand)
    if os.path.exists(path):
        return path
    return str(pkg_cand)


@dataclass
class Config:
    # --- identity ---
    experiment: str = "E0"
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 2

    # --- data ---
    train_manifest: str = "data/train.json"      # points only, NO mask key
    val_manifest: str = "data/val.json"          # masks present (remapped 0..16 at write time)
    image_size: int = 256
    num_classes: int = 17                        # DLRSD classes 0..16 after remap
    background_class: int | None = None          # DLRSD has no background class

    # --- model ---
    sam_checkpoint: str = "../sam_vit_b_01ec64.pth"
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0

    # --- training ---
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 1
    ema_decay: float = 0.999
    grad_clip: float = 5.0
    save_dir: str = "runs/checkpoints"
    save_every: int = 5

    # --- experiment ladder: which components are on ---
    use_prototypes: bool = False         # E2: point-derived prototypes + refinement self-distillation
    use_proto_refine_eval: bool = False  # apply bank.refine() at EVAL time (default off: refinement
                                         # is designed for training-time distillation; eval-time
                                         # correction with prototypes can mislead — measured inert
                                         # at current logit scales, so off-by-default is a no-op)
    use_teacher_student: bool = False    # E3: EMA teacher, per-pixel-gated pseudo labels, consistency
    use_sam_prompt_masks: bool = False   # E3+: per-class SAM binary masks into the fusion
    use_proto_reg: bool = False          # E4: prototype cosine regularisation + FIFO memory-bank growth
    use_negative_prompts: bool = False   # E5: nearest competing-class points as negatives for SAM
    use_confidence_fusion: bool = False  # E6: 3-component confidence gate (agreement+boundary+prototype)
    use_structural_loss: bool = False    # E7: image-aware boundary smoothness loss

    # --- losses ---
    l_point: float = 1.0        # always on (the base supervision)
    l_pseudo: float = 1.0
    l_consistency: float = 1.0
    l_proto: float = 0.5
    l_smooth: float = 0.2
    pseudo_warmup_epochs: int = 5   # l_pseudo ramps 0 -> l_pseudo over these epochs

    # --- per-pixel pseudo-label gate ---
    pseudo_conf_min: float = 0.70   # gate threshold at epoch 0
    pseudo_conf_max: float = 0.80   # gate threshold after tau_ramp_epochs (tightens over time)
    tau_ramp_epochs: int = 10

    # --- prototypes ---
    proto_ema: float = 0.95
    proto_feature_patch: int = 3
    proto_margin: float = 0.05      # top-2 cosine margin for "strong prototype evidence"
    proto_strength: float = 1.0     # how strongly refinement mixes prototype logits in
    proto_pixel_confidence: float = 0.80  # min fused conf for a pixel to feed the bank
    proto_sim_threshold: float = 0.30     # min cosine sim to prototype for bank acceptance
    bank_capacity: int = 512        # per-class FIFO capacity
    proto_reinit_every: int = 5     # re-initialise prototypes from ALL training points every N
                                    # epochs with the CURRENT encoder (prototypes must track the
                                    # evolving feature space — epoch-0-only prototypes go stale
                                    # and the refinement/distillation targets drift; 0 = never)

    # --- fusion weights (E3+/E6) ---
    fusion_w_sem: float = 0.45
    fusion_w_sam: float = 0.25
    fusion_w_proto: float = 0.30

    # --- 3-component confidence (E6) ---
    # The per-pixel discriminator is the prototype component (it varies per
    # pixel); agreement/boundary are image-level priors (SAM-prompted fusion
    # keeps point agreement high by construction, so it must not dominate).
    conf_lam_agreement: float = 0.25   # image-level: agreement with human points
    conf_lam_boundary: float = 0.15    # image-level: boundary/Canny alignment + compactness
    conf_lam_proto: float = 0.60       # per-pixel: cosine similarity to class prototype
    conf_gate_min: float = 0.70        # 3-component gate floor (ramps to conf_gate_max)
    conf_gate_max: float = 0.80

    # --- prompts ---
    max_negative_points: int = 8
    sam_mask_threshold: float = 0.5    # sigmoid(SAM logit) must exceed this for a pixel vote

    # --- misc ---
    class_weighting: bool = True
    rare_class_factor: float = 2.0

    def __post_init__(self):
        if self.device == "cuda" and not __import__("torch").cuda.is_available():
            self.device = "cpu"


def ramp(lo: float, hi: float, epoch: int, ramp_epochs: int) -> float:
    """Linear ramp from lo to hi over ramp_epochs (clamped)."""
    if ramp_epochs <= 0:
        return hi
    t = min(1.0, epoch / ramp_epochs)
    return lo + t * (hi - lo)
