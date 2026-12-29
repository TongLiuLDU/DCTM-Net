from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
if __name__ == "__main__" and os.name != "nt" and not sys.flags.no_user_site:
    os.execve(sys.executable, [sys.executable, "-s", *sys.argv], os.environ.copy())

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from dctmnet.config import AugmentConfig, DATASET_SPECS, PROJECT_ROOT, PROTOCOL, SCORE_ROLE, TrainConfig
from dctmnet.data import default_cache, load_and_validate_cache
from dctmnet.metrics import write_summary
from dctmnet.models import EXPECTED_PARAMETERS
from dctmnet.splits import make_split_plan, split_fingerprint, split_report
from dctmnet.trainer import run_nested_cv
from dctmnet.utils import now_stamp, sha256_file, write_json


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("chapman", "ptbxl"), default="chapman")
    parser.add_argument("--data-root", type=Path, help="Raw dataset directory (auto-builds cache if missing)")
    parser.add_argument("--cache", type=Path, help="Path to preprocessed .npz cache")
    parser.add_argument("--output-dir", type=Path, help="Output directory (defaults under results/)")
    parser.add_argument("--tau", type=int, default=defaults.tau, help="Differential delay step tau (default 8)")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--early-stopping-patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--early-stopping-min-epochs", type=int, default=defaults.early_stopping_min_epochs)
    parser.add_argument("--split-seed", type=int, default=defaults.split_seed)
    parser.add_argument("--train-seed", type=int, default=defaults.train_seed)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--audit-only", action="store_true", help="Validate cache and export splits without training")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.tau < 1:
        parser.error("--tau must be a positive integer")
    if min(args.epochs, args.batch_size, args.lr, args.early_stopping_patience) <= 0 or args.batch_size < 2:
        parser.error("Positive epochs/lr/patience and batch-size >= 2 are required")
    if not 1 <= args.early_stopping_min_epochs <= args.epochs:
        parser.error("Require 1 <= early-stopping-min-epochs <= epochs")
    if not args.folds or len(set(args.folds)) != len(args.folds) or set(args.folds) - {1, 2, 3, 4, 5}:
        parser.error("--folds must be distinct numbers from 1 to 5")

    cache = (args.cache or default_cache(args.dataset)).resolve()
    if not cache.is_file():
        data_root = args.data_root
        if data_root is None:
            default_dir = PROJECT_ROOT / "data" / args.dataset
            if default_dir.is_dir():
                data_root = default_dir
        if data_root is None:
            parser.error(
                f"Cache not found: {cache}. "
                f"Place raw files under data/{args.dataset}/ or pass --data-root /path/to/{args.dataset}."
            )
        if args.dataset == "chapman":
            from scripts.build_chapman_cache import build_cache as build_chapman_cache
            build_chapman_cache(data_root.resolve(), cache)
        else:
            from scripts.build_ptbxl_cache import build_cache as build_ptbxl_cache
            build_ptbxl_cache(data_root.resolve(), cache)

    spec = DATASET_SPECS[args.dataset]
    data = load_and_validate_cache(
        cache,
        expected_classes=spec["classes"],
        group_key=spec["group_key"],
        expected_samples=spec["expected_samples"],
    )

    augmentation = AugmentConfig()
    if args.no_augmentation:
        augmentation = replace(augmentation, amplitude_probability=0.0, shift_probability=0.0, noise_probability=0.0)

    config = TrainConfig(
        tau=args.tau,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_epochs=args.early_stopping_min_epochs,
        split_seed=args.split_seed,
        train_seed=args.train_seed,
        use_amp=args.amp,
        num_workers=args.num_workers,
        augmentation=augmentation,
    )
    plan = make_split_plan(data, config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    default_output = PROJECT_ROOT / "results" / f"{args.dataset}_dctmnet_tau{config.tau}_s{config.split_seed}_t{config.train_seed}_{now_stamp()}"
    output = (args.output_dir or default_output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    write_json(output / "run_manifest.json", {
        "protocol": PROTOCOL,
        "dataset": args.dataset,
        "cache": str(data.cache_path),
        "cache_sha256": sha256_file(cache),
        "split_fingerprint": split_fingerprint(data, plan),
        "train_config": asdict(config),
        "folds": args.folds,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "score_role": SCORE_ROLE,
    })
    write_json(output / "split_plan.json", plan)
    split_report(data, plan).to_csv(output / "split_class_counts.csv", index=False)

    if args.audit_only:
        print(f"AUDIT PASSED: {args.dataset} DCTM-Net (tau={config.tau}, split_seed={config.split_seed}, train_seed={config.train_seed}, records={len(data.y)})", flush=True)
        return

    print(f"{PROTOCOL}: dataset={args.dataset}, tau={config.tau}, split_seed={config.split_seed}, train_seed={config.train_seed}, device={device}", flush=True)
    result = run_nested_cv(data, config, output / "DCTM-Net", device, plan, folds=args.folds, show_progress=not args.quiet)
    if result["parameter_count"] != EXPECTED_PARAMETERS["DCTM-Net"]:
        raise RuntimeError(f"Parameter count mismatch: got {result['parameter_count']}, expected {EXPECTED_PARAMETERS['DCTM-Net']}")

    write_summary(result, output, dataset=args.dataset)
    print(f"\nDONE! Summary saved to: {output / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
