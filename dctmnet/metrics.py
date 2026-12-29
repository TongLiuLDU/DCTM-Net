from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from .config import METRICS, METRIC_HEADERS


def compute_metrics(y_true: np.ndarray, probability: np.ndarray, n_classes: int) -> Dict[str, Any]:
    if probability.shape != (len(y_true), n_classes):
        raise ValueError(f"Probability shape {probability.shape} does not match {(len(y_true), n_classes)}")
    if not np.isfinite(probability).all():
        raise ValueError("Predicted probabilities contain non-finite values")
    prediction = probability.argmax(axis=1)
    per_class_f1 = f1_score(y_true, prediction, labels=np.arange(n_classes), average=None, zero_division=0)
    per_class_auc = []
    for class_index in range(n_classes):
        binary = (y_true == class_index).astype(np.int8)
        per_class_auc.append(
            float("nan") if np.unique(binary).size < 2
            else float(roc_auc_score(binary, probability[:, class_index]))
        )
    valid_auc = int(np.isfinite(per_class_auc).sum())
    return {
        "macro_auc": float(np.nanmean(per_class_auc)) if valid_auc else float("nan"),
        "macro_f1": float(f1_score(y_true, prediction, labels=np.arange(n_classes), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(recall_score(y_true, prediction, labels=np.arange(n_classes), average="macro", zero_division=0)),
        "per_class_f1": per_class_f1.tolist(),
        "per_class_auc": per_class_auc,
        "per_class_support": np.bincount(y_true, minlength=n_classes).tolist(),
        "valid_auc_classes": valid_auc,
        "prediction": prediction,
    }


def _fmt(value: Any, multiplier: float = 1.0, digits: int = 2) -> str:
    try:
        number = float(value) * multiplier
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}f}" if math.isfinite(number) else "—"


def write_summary(result: Dict[str, Any], output: Path, *, dataset: str) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    row = {
        "model": result["model"],
        "tau": result["train_config"]["tau"],
        "parameters": result["parameter_count"],
        "complete_outer_cv": result["complete_outer_cv"],
    }
    for metric in METRICS:
        row[metric + "_mean"] = result["summary"][metric]["mean"]
        row[metric + "_std_across_outer_folds"] = result["summary"][metric]["std_across_outer_folds"]
    pd.DataFrame([row]).to_csv(output / "summary.csv", index=False)

    title = {"chapman": "Chapman–Shaoxing", "ptbxl": "PTB-XL"}.get(dataset, dataset)
    cells = [result["model"], _fmt(result["parameter_count"], 1e-6, 3)]
    for metric, _ in METRIC_HEADERS:
        v = result["summary"][metric]
        cells.append(f"{_fmt(v['mean'], 100)} ± {_fmt(v['std_across_outer_folds'], 100)}")

    md = "\n".join([
        f"# DCTM-Net Outer-Test Summary — {title}",
        "",
        "| Model | Params (M) | " + " | ".join(h for _, h in METRIC_HEADERS) + " |",
        "|---|---:|---:|---:|---:|---:|",
        "| " + " | ".join(cells) + " |",
        "",
    ])
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=output, prefix=".summary.md.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(md)
        os.replace(temporary, output / "summary.md")
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
