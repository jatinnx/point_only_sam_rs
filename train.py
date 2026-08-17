"""Training loop for the point-only framework.

Invariant: the only human label information that touches the model during
training is the (x, y, class) point list. There is no dense cross-entropy and
no mask key in the training dataset — by construction.
"""
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .configs.base import Config, resolve
from .core.losses import (boundary_smoothness_loss, consistency_loss,
                          point_cross_entropy, pseudo_cross_entropy)
from .core.prompts import NegativePromptSampler
from .core.prototypes import PrototypeBank
from .core.pseudo import make_pseudo
from .data.dataset import PairAugment, PointOnlyDataset, collate_points
from .model.point_sam import PointOnlySAM
from .model.sam_lora import clone_teacher, ema_update, trainable_parameters


def _log(msg, log=None):
    print(msg, flush=True)
    if log is not None:
        log.write(msg + "\n")
        log.flush()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_class_weights(cfg: Config, device, log=None):
    """Median-frequency point weighting from the training manifest."""
    items = json.loads(Path(resolve(cfg.train_manifest)).read_text())
    counts = np.zeros(cfg.num_classes)
    for it in items:
        for _, _, c in it.get("points", []):
            if 0 <= int(c) < cfg.num_classes:
                counts[int(c)] += 1
    pos = counts > 0
    median = np.median(counts[pos]) if pos.any() else 1.0
    w = np.ones(cfg.num_classes)
    w[pos] = np.minimum(cfg.rare_class_factor, median / counts[pos])
    _log(f"class point weights: {[round(float(v), 2) for v in w]}", log)
    return torch.tensor(w, dtype=torch.float32, device=device)


def train(cfg: Config, log=None):
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    augment = PairAugment(cfg.image_size, 0.05, 0.20, 0.20, 0.02)
    ds = PointOnlyDataset(resolve(cfg.train_manifest), cfg.image_size, True, augment)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, collate_fn=collate_points,
                    pin_memory=(device.type == "cuda"))

    student = PointOnlySAM(resolve(cfg.sam_checkpoint), cfg.num_classes, str(device),
                           cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout,
                           cfg.background_class).to(device)
    teacher = clone_teacher(student).to(device) if cfg.use_teacher_student else None
    optimizer = torch.optim.AdamW(trainable_parameters(student), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    prompt_sampler = NegativePromptSampler(cfg.max_negative_points)

    need_bank = (cfg.use_prototypes or cfg.use_proto_reg or cfg.use_confidence_fusion)
    bank = None
    if need_bank:
        bank = PrototypeBank(cfg.num_classes, 256, cfg.proto_ema, cfg.proto_feature_patch,
                             cfg.image_size, str(device), cfg.bank_capacity,
                             cfg.proto_sim_threshold)

    class_weights = None
    if cfg.class_weighting:
        class_weights = build_class_weights(cfg, device, log)

    save_dir = Path(resolve(cfg.save_dir))
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- prototype initialisation over the ENTIRE training set (epoch 0) ----
    if bank is not None:
        init_model = teacher if teacher is not None else student
        t0 = time.time()
        _log(f"[{cfg.experiment}] initialising prototypes from ALL training points...", log)
        bank.initialize_from_dataset(init_model, ds.items, cfg.image_size, str(device))
        _log(f"[{cfg.experiment}] prototype init took {time.time() - t0:.1f}s", log)

    _log(f"[{cfg.experiment}] trainable params: "
         f"{sum(p.numel() for p in trainable_parameters(student))}", log)

    for epoch in range(cfg.epochs):
        student.train()
        if teacher is not None:
            teacher.eval()
        l_pseudo_eff = cfg.l_pseudo * min(1.0, epoch / max(1, cfg.pseudo_warmup_epochs))
        ep_loss = 0.0
        n_steps = 0
        t0 = time.time()
        for step, batch in enumerate(dl):
            weak = batch["image_weak"].to(device, non_blocking=True)
            strong = batch["image_strong"].to(device, non_blocking=True)
            points = batch["points"][0].to(device)

            # ---- teacher pseudo-label generation (one encoder call) ----
            t_feat = t_sem = sam_w = fused = pseudo = conf_map = valid = None
            a = b = None
            if teacher is not None:
                with torch.no_grad():
                    t_feat = teacher.encode(weak)
                    t_sem = teacher.semantic_logits(t_feat, weak.shape[-2:])
                    if cfg.use_sam_prompt_masks:
                        sam_w = teacher.sam_class_logits(
                            t_feat, weak.shape[-2], points, prompt_sampler,
                            use_negative=cfg.use_negative_prompts)
                    pseudo, conf_map, valid, fused, a, b = make_pseudo(
                        t_sem, sam_w, t_feat, bank, weak, points, cfg, epoch)

            # ---- student forward ----
            s_feat = student.encode(strong)
            s_sem = student.semantic_logits(s_feat, strong.shape[-2:])

            loss = cfg.l_point * point_cross_entropy(s_sem, points, class_weights)

            if teacher is not None and valid is not None and valid.any():
                loss = loss + l_pseudo_eff * pseudo_cross_entropy(s_sem, pseudo, conf_map, valid)
                loss = loss + cfg.l_consistency * consistency_loss(s_sem, fused)
                if cfg.use_proto_reg:
                    loss = loss + cfg.l_proto * bank.cosine_reg(
                        s_feat, pseudo, conf_map, valid, cfg.proto_pixel_confidence)
            elif cfg.use_prototypes and bank is not None:
                # E2 (no teacher-student yet): distil toward prototype-refined self
                loss = loss + cfg.l_proto * bank.refine_consistency(
                    s_sem, s_feat, cfg.proto_margin, cfg.proto_strength)

            if cfg.use_structural_loss:
                loss = loss + cfg.l_smooth * boundary_smoothness_loss(
                    strong, torch.softmax(s_sem, 1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters(student), cfg.grad_clip)
            optimizer.step()
            if teacher is not None:
                ema_update(student, teacher, cfg.ema_decay)

            # ---- memory-bank growth from gated teacher pixels (E4) ----
            if (bank is not None and cfg.use_proto_reg and teacher is not None
                    and valid is not None and valid.any()):
                bank.update_from_pixels(t_feat, pseudo, conf_map, valid,
                                        cfg.proto_pixel_confidence, cfg.proto_sim_threshold)

            ep_loss += loss.item()
            n_steps += 1
            if step % 10 == 0:
                a_s = "n/a" if a is None else f"{a:.3f}"
                b_s = "n/a" if b is None else f"{b:.3f}"
                proto_s = ""
                if bank is not None and teacher is None and cfg.use_prototypes:
                    st = bank.engagement_stats(s_feat, cfg.proto_margin,
                                               s_sem.shape[-2:])
                    proto_s = (f" proto_str={st['strong_frac']:.4f} "
                               f"top1={st['mean_top1']:.3f}")
                _log(f"[{cfg.experiment}] ep {epoch + 1}/{cfg.epochs} step {step} "
                     f"loss {loss.item():.4f} (pseudo_w={l_pseudo_eff:.2f}) "
                     f"gate_px {int(valid.sum()) if valid is not None else 0} "
                     f"a={a_s} b={b_s}{proto_s}", log)

        _log(f"[{cfg.experiment}] ep {epoch + 1}/{cfg.epochs} mean_loss "
             f"{ep_loss / max(1, n_steps):.4f} ({time.time() - t0:.0f}s)", log)

        # ---- prototypes must track the evolving encoder: re-initialise from ALL
        # training points with the CURRENT weights every proto_reinit_every epochs.
        # Epoch-0-only prototypes go stale as LoRA shifts the feature space, so the
        # distillation/refinement targets drift away from reality (E2@20 dip). ----
        if (bank is not None and cfg.proto_reinit_every > 0
                and (epoch + 1) % cfg.proto_reinit_every == 0):
            reinit_model = teacher if teacher is not None else student
            t1 = time.time()
            _log(f"[{cfg.experiment}] re-initialising prototypes from ALL training points "
                 f"(epoch {epoch + 1})...", log)
            bank.initialize_from_dataset(reinit_model, ds.items, cfg.image_size,
                                         str(device))
            _log(f"[{cfg.experiment}] prototype re-init took {time.time() - t1:.1f}s", log)

        if (epoch + 1) % cfg.save_every == 0:
            ckpt = {
                "experiment": cfg.experiment,
                "epoch": epoch + 1,
                "config": asdict(cfg),
                "student": student.state_dict(),
                "teacher": teacher.state_dict() if teacher is not None else None,
            }
            if bank is not None:
                ckpt["prototypes"] = bank.prototypes.detach().cpu()
                ckpt["prototypes_initialized"] = bank.initialized.detach().cpu()
            path = save_dir / f"{cfg.experiment}_epoch_{epoch + 1:04d}.pt"
            torch.save(ckpt, path)
            _log(f"[{cfg.experiment}] saved {path}", log)
