from __future__ import annotations

import copy
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import DatasetBundle, METRICS, PROTOCOL, SCORE_ROLE, TrainConfig
from .data import make_loader
from .metrics import compute_metrics
from .models import make_dctm
from .splits import check_partition
from .utils import save_checkpoint, save_predictions, seed_everything, state_digest, write_json


def sqrt_inverse_class_weights(labels: np.ndarray, n_classes: int, device: torch.device, max_weight: float) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    if np.any(counts == 0):
        raise ValueError(f"Training partition is missing classes {np.flatnonzero(counts == 0).tolist()}")
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    weights = np.minimum(weights, max_weight)
    weights = weights / weights.mean()
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.model = copy.deepcopy(model).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        source = model.state_dict()
        for name, value in self.model.state_dict().items():
            current = source[name].detach()
            if value.is_floating_point():
                value.mul_(decay).add_(current, alpha=1.0 - decay)
            else:
                value.copy_(current)


def amp_context(enabled: bool, device: torch.device):
    return (
        torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
        if enabled and device.type == "cuda"
        else nullcontext()
    )


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool):
    model.eval()
    labels, probabilities = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with amp_context(use_amp, device):
            logits = model(x)
        labels.append(y.numpy())
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def _cosine_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig):
    minimum_ratio = 1e-5 / config.lr

    def factor(step: int) -> float:
        progress = min(step, config.epochs) / config.epochs
        return minimum_ratio + (1.0 - minimum_ratio) * (1.0 + math.cos(math.pi * progress)) / 2.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one_fold(
    data: DatasetBundle,
    fit_indices: np.ndarray,
    validation_indices: np.ndarray,
    config: TrainConfig,
    device: torch.device,
    output: Path,
    *,
    show_progress: bool = True,
):
    """Train DCTM-Net on inner fit and select best EMA checkpoint by inner-validation Macro F1."""
    output.mkdir(parents=True, exist_ok=True)
    seed = int(config.train_seed)
    seed_everything(seed)

    model = make_dctm(num_classes=len(data.classes), tau=config.tau).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = _cosine_scheduler(optimizer, config)
    criterion = nn.CrossEntropyLoss(
        weight=sqrt_inverse_class_weights(data.y[fit_indices], len(data.classes), device, config.max_class_weight),
        label_smoothing=config.label_smoothing,
    )
    amp = config.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(model, config.ema_decay) if config.ema_decay else None

    train_loader = make_loader(data, fit_indices, config, training=True, seed=seed)
    val_loader = make_loader(data, validation_indices, config, training=False, seed=seed)

    history, best_state, best_epoch, best_f1, stale = [], None, 0, -math.inf, 0
    for epoch in range(1, config.epochs + 1):
        start, loss_sum, samples = time.monotonic(), 0.0, 0
        learning_rate = optimizer.param_groups[0]["lr"]
        model.train()
        progress = tqdm(
            train_loader,
            desc=f"DCTM-Net epoch {epoch}/{config.epochs}",
            leave=False,
            disable=not show_progress or not sys.stderr.isatty(),
            dynamic_ncols=True,
        )
        for x, y in progress:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(amp, device):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            loss_sum += float(loss.detach()) * len(y)
            samples += len(y)
        scheduler.step()

        evaluated = ema.model if ema is not None else model
        val_y, probability = predict(evaluated, val_loader, device, amp)
        if not np.array_equal(val_y, data.y[validation_indices]):
            raise RuntimeError("Inner validation order changed")
        metrics = compute_metrics(val_y, probability, len(data.classes))
        score = metrics["macro_f1"]
        improved = score > best_f1 + 1e-12
        if improved:
            best_f1, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in evaluated.state_dict().items()}
        else:
            stale += 1

        record = {
            "epoch": epoch,
            "training_loss": loss_sum / samples,
            "learning_rate": learning_rate,
            **{f"inner_validation_{key}": metrics[key] for key in METRICS},
            "best_so_far": improved,
            "epochs_without_improvement": stale,
            "epoch_seconds": time.monotonic() - start,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)

        if show_progress:
            print(
                f"[DCTM-Net] epoch={epoch}/{config.epochs} loss={record['training_loss']:.5f} "
                f"lr={learning_rate:.6g} inner_val_F1={score:.4f} best_epoch={best_epoch} stale={stale}",
                flush=True,
            )
        if epoch >= config.early_stopping_min_epochs and stale >= config.early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError("No checkpoint was produced")

    evaluated.load_state_dict(best_state)
    selection = {
        "tau": config.tau,
        "parameter_count": parameters,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "inner_validation_macro_f1": best_f1,
        "fit_seed": seed,
        "state_sha256": state_digest(best_state),
    }
    write_json(output / "selection.json", selection)
    return evaluated, selection, best_state


def run_nested_cv(
    data: DatasetBundle,
    config: TrainConfig,
    output: Path,
    device: torch.device,
    plan: List[Dict[str, Any]],
    *,
    folds=None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Run nested 5-fold grouped cross-validation for DCTM-Net."""
    output.mkdir(parents=True, exist_ok=True)
    chosen_folds = list(range(1, config.outer_folds + 1)) if folds is None else list(folds)
    probability = np.full((len(data.y), len(data.classes)), np.nan, dtype=np.float32)
    fold_id = np.zeros(len(data.y), dtype=np.int16)
    rows, selections, parameter_counts = [], [], set()

    for partition in plan:
        fold = partition["fold"]
        if fold not in chosen_folds:
            continue
        check_partition(
            data,
            partition["inner_fit"],
            partition["inner_validation"],
            partition["outer_test"],
            partition["outer_development"],
        )
        started = time.monotonic()
        fold_dir = output / f"fold_{fold}"
        if show_progress:
            print(
                f"[DCTM-Net] fold={fold}/{config.outer_folds} tau={config.tau} "
                f"fit={len(partition['inner_fit'])} val={len(partition['inner_validation'])} "
                f"test={len(partition['outer_test'])} seed={config.train_seed}",
                flush=True,
            )

        selected_model, selection, selected_state = train_one_fold(
            data,
            partition["inner_fit"],
            partition["inner_validation"],
            config,
            device,
            fold_dir,
            show_progress=show_progress,
        )
        save_checkpoint(output / f"fold_{fold}_selected.pt", {
            "model": "DCTM-Net",
            "fold": fold,
            "protocol": PROTOCOL,
            "classes": data.classes,
            **selection,
            "state_dict": selected_state,
        })

        test_indices = partition["outer_test"]
        test_loader = make_loader(data, test_indices, config, training=False, seed=config.train_seed)
        test_y, test_probability = predict(selected_model, test_loader, device, config.use_amp and device.type == "cuda")
        if not np.array_equal(test_y, data.y[test_indices]):
            raise RuntimeError("Outer test prediction order changed")

        save_predictions(
            fold_dir / "outer_test_predictions.npz",
            y=test_y,
            probability=test_probability,
            prediction=test_probability.argmax(axis=1),
            classes=np.asarray(data.classes),
            groups=data.groups[test_indices],
            record_id=data.record_ids[test_indices],
            original_index=test_indices,
            fold=np.full(len(test_indices), fold, dtype=np.int16),
        )
        probability[test_indices], fold_id[test_indices] = test_probability, fold
        metrics = compute_metrics(test_y, test_probability, len(data.classes))
        row = {
            "fold": fold,
            "split_seed": config.split_seed,
            "fit_seed": config.train_seed,
            "tau": config.tau,
            "selected_epoch": selection["best_epoch"],
            "inner_epochs_ran": selection["epochs_ran"],
            "inner_best_macro_f1": selection["inner_validation_macro_f1"],
            "n_inner_fit": len(partition["inner_fit"]),
            "n_inner_validation": len(partition["inner_validation"]),
            "n_outer_test": len(test_indices),
            "elapsed_seconds": time.monotonic() - started,
            **{key: metrics[key] for key in (*METRICS, "valid_auc_classes")},
        }
        rows.append(row)
        selections.append({"fold": fold, **selection})
        parameter_counts.add(selection["parameter_count"])
        pd.DataFrame(rows).to_csv(output / "fold_outer_test_metrics.csv", index=False)
        print(
            f"[DCTM-Net] OUTER TEST fold={fold} epoch={row['selected_epoch']} "
            f"AUC={metrics['macro_auc']*100:.2f}% F1={metrics['macro_f1']*100:.2f}% "
            f"Acc={metrics['accuracy']*100:.2f}%",
            flush=True,
        )
        del selected_model, selected_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    evaluated = fold_id > 0
    complete = len(chosen_folds) == config.outer_folds
    if complete and not np.all(evaluated):
        raise RuntimeError("Full five-fold evaluation did not cover every record")
    pooled = compute_metrics(data.y[evaluated], probability[evaluated], len(data.classes))
    metric_summary = {
        m: {
            "mean": float(np.nanmean([r[m] for r in rows])),
            "std_across_outer_folds": float(np.nanstd([r[m] for r in rows], ddof=0)),
        }
        for m in METRICS
    }
    result = {
        "model": "DCTM-Net",
        "cv_mode": PROTOCOL,
        "score_role": SCORE_ROLE,
        "complete_outer_cv": complete,
        "evaluated_folds": chosen_folds,
        "parameter_count": next(iter(parameter_counts)),
        "train_config": asdict(config),
        "folds": rows,
        "selections": selections,
        "summary": metric_summary,
        "pooled_outer_test": {k: v for k, v in pooled.items() if k != "prediction"},
    }
    save_predictions(
        output / "outer_test_predictions.npz",
        y=data.y[evaluated],
        probability=probability[evaluated],
        prediction=pooled["prediction"],
        groups=data.groups[evaluated],
        record_id=data.record_ids[evaluated],
        classes=np.asarray(data.classes),
        fold=fold_id[evaluated],
        original_index=np.flatnonzero(evaluated),
    )
    pd.DataFrame({
        "class": data.classes,
        "support": pooled["per_class_support"],
        "pooled_outer_test_f1": pooled["per_class_f1"],
        "pooled_outer_test_auc": pooled["per_class_auc"],
    }).to_csv(output / "pooled_outer_test_per_class.csv", index=False)
    cm = confusion_matrix(data.y[evaluated], pooled["prediction"], labels=np.arange(len(data.classes)))
    pd.DataFrame(cm, index=data.classes, columns=data.classes).to_csv(output / "pooled_outer_test_confusion_counts.csv")
    write_json(output / "result.json", result)
    return result
