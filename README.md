# point_only_sam_rs

Point-only SAM-based semantic segmentation for remote sensing (DLRSD, 17 classes).

**The claim**: with only 5 labelled pixels per class per training image and **no dense
masks anywhere in training**, a SAM-based model can produce pixel-accurate segmentation
competitive with dense supervision.

**The central invariant**: the training split never sees a dense mask. Dense masks exist
only (a) in `data/make_manifests.py` to *generate the point coordinates*, and (b) in the
val manifest for evaluation. There is no dense cross-entropy anywhere in this codebase.

## Quick start

```bash
# from the repo root (point_only_sam_rs/ is a package; no PYTHONPATH needed)

# 1. (once) build manifests: train.json (points only) + val.json (masks)
.venv/bin/python point_only_sam_rs/data/make_manifests.py

# 1b. (once) render the weak labels as real images (point masks / overlays / 1-channel)
.venv/bin/python -m point_only_sam_rs.data.make_point_images
#   -> data/train_point_masks/, data/train_point_overlays/, data/train_point_1cmasks/, data/legend.png

# 2. run an experiment
.venv/bin/python -m point_only_sam_rs.run_experiment \
    --config point_only_sam_rs/configs/e1_point_only.py          # or e2..e8
# useful flags: --epochs N --save-every N --log FILE --train-manifest X --val-manifest Y

# 3. evaluate a checkpoint
.venv/bin/python -m point_only_sam_rs.run_experiment \
    --evaluate --config point_only_sam_rs/configs/e8_full.py \
    --checkpoint point_only_sam_rs/runs/checkpoints/E8_epoch_0005.pt

# 3b. ...and save the segmented images (coloured maps + overlays + GT + legend)
.venv/bin/python -m point_only_sam_rs.run_experiment \
    --evaluate --config point_only_sam_rs/configs/e8_full.py \
    --checkpoint point_only_sam_rs/runs/checkpoints/E8_epoch_0005.pt \
    --save-preds point_only_sam_rs/runs/predictions/E8_ep5
#   -> runs/predictions/E8_ep5/<image_id>.png, <image_id>_overlay.png, <image_id>_gt.png, legend.png
```

> **Artifacts**: every checkpoint, training/eval log, and prediction set lives under
> `runs/` with a fixed naming convention — see `runs/README.md` (the experiment map:
> which tag = which model, results table, exact run commands).

## Experiment ladder — one config per experiment

| Exp | Config file | Added component | Enabled flags |
|---|---|---|---|
| E1 | `configs/e1_point_only.py` | SAM + point CE only | (baseline) |
| E2 | `configs/e2_prototypes.py` | point-derived prototypes + refine self-distillation | `use_prototypes` |
| E3 | `configs/e3_teacher_student.py` | EMA teacher, per-pixel-gated pseudo labels, consistency | `use_teacher_student`, `use_sam_prompt_masks` |
| E4 | `configs/e4_proto_reg.py` | prototype regularisation + FIFO memory bank | `use_proto_reg` |
| E5 | `configs/e5_neg_prompts.py` | negative prompt calibration | `use_negative_prompts` |
| E6 | `configs/e6_fusion.py` | confidence-aware fusion (3-component gate) | `use_confidence_fusion` |
| E7 | `configs/e7_structural.py` | image-aware boundary smoothness | `use_structural_loss` |
| E8 | `configs/e8_full.py` | full system | all of the above |

Each config is a Python dataclass that imports the previous experiment and flips one flag
(`dataclasses.replace`), so `git diff` between configs is exactly the change. Configs live
in `configs/` and are loaded by `run_experiment.py`.

## Key design decisions (and why)

1. **No dense masks in training.** `make_manifests.py` samples points from dense masks,
   then writes train manifests with **no `mask` key**; `PointOnlyDataset(training=True)`
   raises if a mask key is present (fail-fast contract). Val masks are remapped
   1..17 → 0..16 **at write time** into `data/val_masks_remapped/` — no load-time offset
   hack.
2. **Prototype init over the whole training set.** `PrototypeBank.initialize_from_dataset`
   aggregates every labelled point across all 630 images before epoch 1 (~3150 features
   per class), instead of the first batch. This fixes the fragile "5-pixel prototype"
   problem.
3. **Per-pixel confidence gate.** Every pixel is judged independently; an image
   contributes whatever pixels pass. The threshold ramps (0.70 → 0.80 over
   `tau_ramp_epochs`). For E3–E5 the confidence is the *max agreement of any evidence
   source* (semantic max, SAM claim strength, prototype cosine) — averaged fused
   probabilities stay dilute early and would stall the loop; E6 switches to the weighted
   three-component score (point agreement + boundary + prototype cosine).
4. **One encoder call per step.** `PointOnlySAM.encode()` runs the image encoder once; the
   embedding is shared by the semantic decoder and all 17 per-class SAM mask decodes
   (verified against `segment_anything` 1.0's `MaskDecoder.forward`). No `SamPredictor`,
   no re-encoding: ~0.6 s/step instead of ~2 s+.
5. **`sam_hard_labels` replaces the broken normalisation.** Per-pixel argmax over binary
   class logits gives a hard one-hot vote; pixels no class claims contribute nothing.
6. **Progressive pseudo warmup.** `l_pseudo` ramps 0 → target over `pseudo_warmup_epochs`.
7. **Proper FIFO memory bank.** Per-class `deque(maxlen=bank_capacity)` of normalised
   features fed by gated pseudo pixels; prototypes EMA-update from the bank mean.
8. **`point_agreement` returns `None` when there are no points** — the caller skips the
   image (no fake 1.0).
9. **Evaluation is graceful**: mIoU / PA / mPrec when masks exist, a clear message when
   they don't.

## Layout

```
point_only_sam_rs/
├── configs/        base.py (Config dataclass) + e1..e8 (one flag apart)
├── data/           make_manifests.py, dataset.py, generated manifests + remapped masks
├── model/          sam_lora.py, decoder.py, point_sam.py (shared-encoder wrapper)
├── core/           prototypes.py, pseudo.py, losses.py, prompts.py  (the research)
├── train.py        training loop (no dense CE — it does not exist here)
├── evaluate.py     mIoU / PA / mPrec
└── run_experiment.py  loads a config file, trains or evaluates
```

## Environment

Python 3.12 venv at the repo root (`.venv`): torch 2.13, segment_anything 1.0,
opencv, numpy. GPU: NVIDIA RTX 2000 Ada (16 GB). Data is the sibling `dlrsd/` directory
(630 train images + 1319 held-out test images); manifests embed absolute paths.
