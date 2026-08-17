"""Evaluation: mIoU, pixel accuracy (PA) and mean precision (mPrec).

Dense masks are used HERE ONLY (the one place they may appear). If the val
manifest has no masks, the run is counted and reported gracefully instead of
crashing. Optionally applies prototype refinement to the predictions when the
checkpoint carries prototypes (so E2+ can be measured with refinement on).
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .configs.base import Config, resolve
from .data.dataset import PointOnlyDataset, collate_points
from .model.point_sam import PointOnlySAM


def _out(msg: str, log=None):
    print(msg, flush=True)
    if log is not None:
        log.write(msg + "\n")
        log.flush()


def evaluate(cfg: Config, checkpoint: str, val_manifest: str | None = None, log=None,
             save_preds: str | None = None):
    """Evaluate a checkpoint. With ``save_preds`` set, writes per-image
    coloured segmentation maps, overlays and GT to that directory:
      <dir>/<image_id>.png          predicted class map (coloured)
      <dir>/<image_id>_overlay.png  prediction overlaid on the image
      <dir>/<image_id>_gt.png       ground-truth map (when masks exist)
      <dir>/legend.png              class colour legend
    """
    device = torch.device(cfg.device)
    manifest = val_manifest or cfg.val_manifest
    ds = PointOnlyDataset(resolve(manifest), cfg.image_size, False)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers,
                    collate_fn=collate_points)
    pred_dir = None
    if save_preds:
        from .core.colors import make_legend
        pred_dir = Path(resolve(save_preds))
        pred_dir.mkdir(parents=True, exist_ok=True)
        (pred_dir / "legend.png").write_bytes(cv2.imencode(".png", make_legend())[1].tobytes())

    model = PointOnlySAM(resolve(cfg.sam_checkpoint), cfg.num_classes, str(device),
                         cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout,
                         cfg.background_class).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get("teacher") or ckpt.get("student")
    if state is None:
        raise KeyError(f"checkpoint has neither 'teacher' nor 'student': {list(ckpt)}")
    model.load_state_dict(state, strict=False)
    model.eval()

    use_refine = bool(ckpt.get("prototypes") is not None and cfg.use_prototypes
                      and cfg.use_proto_refine_eval)
    if use_refine:
        from .core.prototypes import PrototypeBank
        bank = PrototypeBank(cfg.num_classes, 256, image_size=cfg.image_size,
                             device=str(device))
        bank.prototypes.copy_(ckpt["prototypes"].to(device))
        bank.initialized.copy_(ckpt["prototypes_initialized"].to(device))

    conf = np.zeros((cfg.num_classes, cfg.num_classes), dtype=np.int64)
    n_with_mask = 0
    n_total = 0
    with torch.no_grad():
        for batch in dl:
            n_total += 1
            image = batch["image_weak"].to(device)
            feat = model.encode(image)
            logits = model.semantic_logits(feat, image.shape[-2:])
            if use_refine:
                logits = bank.refine(logits, feat, cfg.proto_margin, cfg.proto_strength)
            pred = logits.argmax(1)
            if "mask" in batch:
                gt = batch["mask"].to(device)
                n_with_mask += 1
                for y, p in zip(gt.view(-1).cpu().numpy(), pred.view(-1).cpu().numpy()):
                    if 0 <= int(y) < cfg.num_classes:
                        conf[int(y), int(p)] += 1
            if pred_dir is not None:
                _save_prediction_images(batch, pred, gt if "mask" in batch else None,
                                        pred_dir)

    if pred_dir is not None:
        _out(f"saved predictions to {pred_dir} ({n_total} images)", log)
    _out(f"evaluated {n_total} images ({n_with_mask} with masks)", log)
    if n_with_mask == 0:
        _out("no dense masks in manifest — skipping mIoU/PA/mPrec", log)
        return

    per_class = {}
    ious, precs, recs = [], [], []
    for c in range(cfg.num_classes):
        tp = conf[c, c]
        fn = conf[c].sum() - tp
        fp = conf[:, c].sum() - tp
        denom = tp + fn + fp
        iou = float(tp / denom) if denom else float("nan")
        prec = float(tp / (tp + fp)) if (tp + fp) else float("nan")
        rec = float(tp / (tp + fn)) if (tp + fn) else float("nan")
        ious.append(iou)
        precs.append(prec)
        recs.append(rec)
        per_class[c] = {"IoU": iou, "Prec": prec, "Recall": rec}
    pa = float(conf.diagonal().sum()) / max(1, int(conf.sum()))
    _out(f"mIoU: {float(np.nanmean(ious)):.4f}", log)
    _out(f"PA:   {pa:.4f}", log)
    _out(f"mPrec:{float(np.nanmean(precs)):.4f}  mRecall:{float(np.nanmean(recs)):.4f}", log)
    _out("per_class_IoU: " + str([round(v, 4) for v in ious]), log)


def _save_prediction_images(batch, pred, gt, pred_dir):
    """Write coloured prediction / overlay / GT PNGs for one image."""
    import cv2
    from .core.colors import colorize, overlay
    image_id = batch["image_id"][0]
    img = (batch["image_weak"][0].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype("uint8")
    p = pred[0].cpu().numpy().astype("uint8")
    cv2.imwrite(str(pred_dir / f"{image_id}.png"),
                cv2.cvtColor(colorize(p), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(pred_dir / f"{image_id}_overlay.png"),
                cv2.cvtColor(overlay(img, p), cv2.COLOR_RGB2BGR))
    if gt is not None:
        g = gt[0].cpu().numpy().astype("uint8")
        cv2.imwrite(str(pred_dir / f"{image_id}_gt.png"),
                    cv2.cvtColor(colorize(g), cv2.COLOR_RGB2BGR))
