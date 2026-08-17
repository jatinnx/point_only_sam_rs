# runs/ — Experiment Artifacts (checkpoints · logs · predictions)

Everything produced by training/evaluation lives here, in one place, with one
naming convention. If you can read this file, you can tell which model is
which.

## Naming convention

| Artifact | Pattern | Example |
|---|---|---|
| Model checkpoint | `<EXP>_epoch_XXXX.pt` | `E2_epoch_0010.pt` |
| Training log | `<EXP>_train.log` | `E2_train.log` |
| Eval log (metrics) | `<EXP>_ep<N>_eval.log` | `E1_ep50_eval.log` |
| Eval stdout mirror | `<EXP>_ep<N>_eval_stdout.log` | `E1_ep50_eval_stdout.log` |
| Prediction images | `predictions/<EXP>_ep<N>/` | `predictions/E1_ep50/` |

`<EXP>` is the experiment tag: **E1 … E8**. The mapping of tag → what the model
actually is is in the table below — always look there first. `<N>` is the
epoch the checkpoint/eval came from. Checkpoints are saved every 5 epochs
(`_epoch_0005, _0010, …`).

## Directory layout

```
point_only_sam_rs/runs/
├── README.md            ← you are here
├── checkpoints/         ← ALL model checkpoints (E1 run 2 live, E2 run 3 future)
│   └── archive_pre_clean_data/   ← 15 old-data checkpoints (E1@5..50, E2@5..25) — kept as
│                                    the historical record; superseded by the clean-data relaunch
├── logs/                ← training logs + eval logs (metrics) + stdout mirrors
└── predictions/         ← per-checkpoint prediction images
    └── <EXP>_ep<N>/         (pred map, overlay, GT, legend per test image)
```

All paths below are relative to the **repo root** (`/home/cse-sdpl/Downloads/point_only_semseg`).

## The experiment ladder — which model is what

Each experiment adds ONE mechanism to the previous (configs in `../configs/`),
so every mIoU delta is attributable. All models share the same SAM ViT-B LoRA
encoder + semantic decoder; they differ only in the training mechanisms.

| Exp | What it is | Config file | Mechanism added | Status |
|---|---|---|---|---|
| E0 | Dense-supervised reproduction (Chakravorty baseline) | — (legacy codebase) | Dense CE on 9% subset | Reference only |
| **E1** | Point-only baseline | `configs/e1_point_only.py` | Point cross-entropy, 5 px/class | 🔄 **Run 2 (CLEAN data)** — training ep ~1/50; run-1 (old data) done, archived |
| **E2** | + point-derived prototypes | `configs/e2_prototypes.py` | Prototype bank + refine distillation, **re-init every 5 epochs** | ⏳ Waits for E1 run 2; runs 1–2 (old data) evaluated & archived |
| E3 | + teacher–student self-training | `configs/e3_teacher_student.py` | Teacher EMA + SAM prompt masks + gated pseudo-labels | Pending |
| E4 | + prototype regularisation | `configs/e4_proto_reg.py` | Proto-reg loss + FIFO memory bank | Pending |
| E5 | + negative prompt calibration | `configs/e5_neg_prompts.py` | Negative points to separate confused classes | Pending |
| E6 | + confidence-aware fusion | `configs/e6_fusion.py` | Weighted 3-source confidence gate | Pending |
| E7 | + structural regulariser | `configs/e7_structural.py` | Boundary smoothness / topology loss | Pending |
| E8 | Full point-only system | `configs/e8_full.py` | All of the above | Pending |

## Results so far (full 1,319-image held-out test set)

| Model | mIoU | PA | mPrec / mRecall | Notes |
|---|---|---|---|---|
| Chakravorty et al. (mixed: 9% dense + points) | 0.6486 | — | — | SOTA headline, reference only |
| **E1 @ ep 5** (old data) | 0.4627 | 0.6580 | 0.5846 / 0.7171 | First point-only result |
| **E1 @ ep 10** (old data) | 0.5105 | 0.6911 | 0.6500 / 0.7205 | |
| **E1 @ ep 50 (final, old data)** | **0.5188** | 0.6926 | 0.6689 / 0.6930 | E1 ceiling; loss plateaued |
| **E2 @ ep 5** (old data) | 0.4591 | 0.6538 | 0.5822 / 0.7149 | Parity with E1@5 (0.4627) — first-touch null result |
| **E2 @ ep 10** (old data) | 0.5082 | 0.6898 | 0.6465 / 0.7207 | Aggregate parity BUT **860/1319 images (65.2%) worse** — phantom-class hallucination (buildings/bare soil/field) from misaligned prototypes + distillation; see `report_figs/e2_vs_e1_scenes.png` and `runs/analyze_e1_vs_e2.py` |
| **E2 @ ep 20** (old data) | 0.4962 | 0.6774 | 0.6577 / 0.6862 | Mild dip from E2@10 — **NOT** the 0.2957 "collapse" claimed in one audit (does not reproduce; no class at zero). Log `logs/E2_ep20_eval.log` |
| **E1 run 2 @ ep N** (clean data) | 🔄 | | | Re-establishing the baseline on regenerated points (0% boundary) |
| E3–E8 | — | — | — | Pending |

E1 reached ~80% of the mixed-supervision headline with **zero** dense labels.
E2 tests whether point-derived prototypes lift the ceiling (target: precision /
over-spreading on airplane, mobile home, tanks). On the OLD points (16% on class
boundaries) E2 stayed at aggregate parity with E1 (ep5/10) then dipped slightly
(ep20 0.4962) — **and the per-image audit showed the parity was bimodal: prototypes
actively hurt 65% of images** (coast scenes get phantom classes: sea→field,
ship→cars, sand→field, bare soil→pavement in prototype space).

**2026-08-15 fixes (all in code, verified by smoke test):**
1. **Boundary points eliminated** — `make_manifests.py` erodes each class mask to
   interior pixels and enforces ≥10px same-class separation (16.0% → 0.00% boundary).
2. **Prototype freshness** — prototypes were frozen at epoch-0 values for all 50
   epochs (the real E2 gap). `train.py` now re-initialises the bank from ALL training
   points with the CURRENT encoder every `proto_reinit_every=5` epochs.
3. **Diagnostics** — E2's log now shows `proto_str=` (fraction of strong-margin
   pixels) and `top1=` (mean top-1 cosine) instead of silent `gate_px 0`.
4. **Eval-refine guard** — `evaluate.py` only applies prototype refinement when
   `use_proto_refine_eval` is set (default off; measured inert anyway).

Because the fixes change training, **E1 and E2 are being re-run from scratch on the
regenerated points** (E1 run 2 → E2 run 3). Old-data results above remain as the
historical record; new evals will be logged as run-2/3 files. Checkpoints from the
old data are archived in `checkpoints/archive_pre_clean_data/` (15 files).

The 0.2957 "collapse" figure from a 2026-08-15 audit **does not reproduce** —
measured E2@20 is 0.4962 with no class at zero. Of that audit's six fixes, the
boundary-point (Fix 5) and frozen-prototype (Fix 3) findings were real and are now
fixed; the eval-refine harm claim (Fix 1) was disproven by A/B (0.4962 vs 0.4967).

## How to run things (from the repo root)

```bash
# Train an experiment (50 epochs, ckpt every 5, log to runs/logs/<EXP>_train.log)
.venv/bin/python -u -m point_only_sam_rs.run_experiment \
    --config point_only_sam_rs/configs/e2_prototypes.py \
    --save-dir /home/cse-sdpl/Downloads/point_only_semseg/point_only_sam_rs/runs/checkpoints \
    --log point_only_sam_rs/runs/logs/E2_train.log

# Evaluate a checkpoint on the full test set (+ save prediction images)
.venv/bin/python -u -m point_only_sam_rs.run_experiment --evaluate \
    --config point_only_sam_rs/configs/e1_point_only.py \
    --checkpoint point_only_sam_rs/runs/checkpoints/E1_epoch_0050.pt \
    --save-preds point_only_sam_rs/runs/predictions/E1_ep50 \
    --log point_only_sam_rs/runs/logs/E1_ep50_eval.log
```

Detach long runs with `setsid bash -c '… </dev/null >> <stdout-mirror> 2>&1' &`
(plain `nohup … &` dies when the shell exits).

## House rules

- **One checkpoint dir, one log dir, one predictions dir** — never create
  sibling `runs/` trees at the repo root.
- Keep the `<EXP>_epoch_XXXX.pt` naming; never rename checkpoints after the
  fact (evaluate commands and docs reference them).
- Every eval writes its metrics to `logs/<EXP>_ep<N>_eval.log` (the stdout
  mirror is a duplicate for debugging only).
- **CLI path footgun**: `resolve()` double-anchors repo-root-relative args — never
  pass `--save-preds point_only_sam_rs/runs/...` or `--log point_only_sam_rs/runs/...`
  (creates nested `point_only_sam_rs/point_only_sam_rs/...` dirs). Use
  package-relative (`runs/...`) or **absolute** paths. The `--checkpoint` arg is
  used raw (CWD-relative).
- Prediction image sets are ~4,000 files each — delete old sets only after the
  paper figures are finalised.
