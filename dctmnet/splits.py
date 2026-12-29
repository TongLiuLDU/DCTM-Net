from __future__ import annotations

import hashlib
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import DatasetBundle, TrainConfig


def check_partition(data: DatasetBundle, fit, val, test, development) -> None:
    parts = [np.asarray(x, dtype=np.int64) for x in (fit, val, test)]
    for idx in parts:
        if not len(idx) or len(np.unique(idx)) != len(idx):
            raise ValueError("Empty partition or duplicate record indices")
        if idx.min() < 0 or idx.max() >= len(data.y):
            raise ValueError("Partition index is outside the dataset")
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if np.intersect1d(parts[a], parts[b]).size:
            raise ValueError("Record overlap across fit/inner-validation/outer-test")
        if np.intersect1d(data.groups[parts[a]], data.groups[parts[b]]).size:
            raise ValueError("Group overlap across fit/inner-validation/outer-test")
    if not np.array_equal(np.sort(np.concatenate(parts[:2])), np.sort(development)):
        raise ValueError("Inner partitions do not exactly cover outer development records")
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(data.y))):
        raise ValueError("Fit, inner-validation and test do not cover the dataset")
    for name, indices in (("inner fit", fit), ("inner validation", val)):
        missing = np.flatnonzero(np.bincount(data.y[indices], minlength=len(data.classes)) == 0)
        if len(missing):
            raise ValueError(f"{name} is missing classes {missing.tolist()}; revise the split design")


def make_split_plan(data: DatasetBundle, config: TrainConfig) -> List[Dict[str, Any]]:
    outer = StratifiedGroupKFold(n_splits=config.outer_folds, shuffle=True, random_state=config.split_seed)
    plan, coverage = [], np.zeros(len(data.y), dtype=np.int16)
    for fold, (development, test) in enumerate(outer.split(data.x, data.y, data.groups), 1):
        inner_seed = int(config.split_seed)
        inner = StratifiedGroupKFold(n_splits=config.inner_folds, shuffle=True, random_state=inner_seed)
        inner_splits = list(inner.split(data.x[development], data.y[development], data.groups[development]))
        fit_rel, val_rel = inner_splits[config.inner_validation_fold - 1]
        fit, val = development[fit_rel], development[val_rel]
        check_partition(data, fit, val, test, development)
        coverage[test] += 1
        train_seed = int(config.train_seed)
        plan.append({
            "fold": fold,
            "outer_development": development,
            "inner_fit": fit,
            "inner_validation": val,
            "outer_test": test,
            "outer_split_seed": int(config.split_seed),
            "inner_split_seed": inner_seed,
            "fit_seed": train_seed,
            "train_loader_seed": train_seed,
            "validation_loader_seed": train_seed,
            "test_loader_seed": train_seed,
        })
    if not np.all(coverage == 1):
        raise ValueError("Every record must be an outer-test record exactly once")
    return plan


def split_fingerprint(data: DatasetBundle, plan: List[Dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in plan:
        digest.update(str(row["fold"]).encode())
        for key in ("inner_fit", "inner_validation", "outer_test"):
            digest.update(key.encode())
            digest.update(np.asarray(data.record_ids[row[key]], dtype=str).tobytes())
            digest.update(np.asarray(data.groups[row[key]], dtype=str).tobytes())
    return digest.hexdigest()


def split_report(data: DatasetBundle, plan: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for fold in plan:
        for role in ("inner_fit", "inner_validation", "outer_test"):
            indices = fold[role]
            counts = np.bincount(data.y[indices], minlength=len(data.classes))
            rows.append({
                "fold": fold["fold"],
                "role": role,
                "records": len(indices),
                "groups": len(np.unique(data.groups[indices])),
                "group_key": data.group_key,
                **{str(label): int(n) for label, n in zip(data.classes, counts)},
            })
    return pd.DataFrame(rows)
