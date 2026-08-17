"""Run an experiment from a config file.

Examples (from the repo root):
  python -m point_only_sam_rs.run_experiment --config point_only_sam_rs/configs/e1_point_only.py
  python -m point_only_sam_rs.run_experiment --config point_only_sam_rs/configs/e8_full.py --epochs 20
  python -m point_only_sam_rs.run_experiment --evaluate \
      --config point_only_sam_rs/configs/e8_full.py \
      --checkpoint point_only_sam_rs/runs/checkpoints/E8_epoch_0005.pt
"""
import argparse
import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path

from .configs.base import Config, PACKAGE_ROOT, resolve
from .evaluate import evaluate
from .train import train


def load_config(path: str) -> Config:
    path = Path(resolve(path))
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    sys.path.insert(0, str(path.parent))          # so configs can `from base import Config`
    spec = importlib.util.spec_from_file_location("exp_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "CONFIG"):
        raise ValueError(f"{path} must define CONFIG (a Config instance)")
    return mod.CONFIG


def _print_config(cfg: Config, log=None):
    lines = [f"===== {cfg.experiment} ====="] + [f"  {k}: {v}" for k, v in asdict(cfg).items()]
    for ln in lines:
        print(ln, flush=True)
        if log is not None:
            log.write(ln + "\n")
            log.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a point-only SAM experiment")
    parser.add_argument("--config", required=True, help="path to a configs/eX_*.py file")
    parser.add_argument("--evaluate", action="store_true",
                        help="evaluate a checkpoint instead of training")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--save-preds", default=None,
                        help="(with --evaluate) write per-image coloured segmentation "
                             "maps to this directory")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-manifest", default=None)
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda | cpu (default: from config)")
    parser.add_argument("--log", default=None, help="also append log output to this file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.train_manifest:
        cfg.train_manifest = args.train_manifest
    if args.val_manifest:
        cfg.val_manifest = args.val_manifest
    if args.save_dir:
        cfg.save_dir = args.save_dir
    if args.save_every is not None:
        cfg.save_every = args.save_every
    if args.device is not None:
        cfg.device = args.device

    log = None
    if args.log:
        p = Path(resolve(args.log))
        p.parent.mkdir(parents=True, exist_ok=True)
        log = open(p, "a")
    _print_config(cfg, log)

    if args.evaluate:
        if not args.checkpoint:
            parser.error("--evaluate requires --checkpoint")
        evaluate(cfg, args.checkpoint, log=log, save_preds=args.save_preds)
    else:
        train(cfg, log=log)
    if log is not None:
        log.close()


if __name__ == "__main__":
    main()
