from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .config import AugmentConfig, DATASET_SPECS, DatasetBundle, PROJECT_ROOT, TrainConfig


def default_cache(dataset: str) -> Path:
    return PROJECT_ROOT / "cache" / DATASET_SPECS[dataset]["cache_filename"]


def _normalise_signal_array(x: np.ndarray) -> np.ndarray:
    if x.ndim == 2:
        x = x[:, None, :]
    if x.ndim != 3 or x.shape[1] != 1:
        raise ValueError(f"Expected signal shape [N, 2500] or [N, 1, 2500], got {x.shape}")
    if not np.isfinite(x).all():
        bad = int(np.size(x) - np.isfinite(x).sum())
        raise ValueError(f"Signal cache contains {bad} non-finite values")
    return np.asarray(x, dtype=np.float32)


def load_and_validate_cache(
    cache_path: Path,
    *,
    expected_classes: Sequence[str],
    group_key: str,
    expected_samples: Optional[int],
    expected_length: int = 2500,
) -> DatasetBundle:
    def text_array(values: np.ndarray) -> np.ndarray:
        return np.asarray(
            [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]
        )

    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    with np.load(cache_path, allow_pickle=True) as data:
        signal_key = "X_raw" if "X_raw" in data.files else "X" if "X" in data.files else None
        if signal_key is None:
            raise KeyError(f"{cache_path} must contain X_raw or X; found {data.files}")
        missing = sorted({"y", group_key}.difference(data.files))
        if missing:
            raise KeyError(f"Cache is missing required keys {missing}. Available keys: {data.files}")
        x = _normalise_signal_array(data[signal_key])
        y = np.asarray(data["y"], dtype=np.int64)
        groups = text_array(np.asarray(data[group_key]))
        record_ids = (
            text_array(np.asarray(data["record_id"]))
            if "record_id" in data.files
            else np.asarray([f"record_{i}" for i in range(len(y))])
        )
        cached_classes = (
            tuple(v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in data["classes"].tolist())
            if "classes" in data.files
            else tuple(expected_classes)
        )

    n = len(y)
    if not (len(x) == len(groups) == len(record_ids) == n):
        raise ValueError(f"Length mismatch: X={len(x)}, y={n}, {group_key}={len(groups)}, record_id={len(record_ids)}")
    if expected_samples is not None and n != expected_samples:
        raise ValueError(f"Expected {expected_samples} records, found {n}")
    if x.shape[-1] != expected_length:
        raise ValueError(f"Expected {expected_length} samples per record, found {x.shape[-1]}")
    if tuple(expected_classes) != cached_classes:
        raise ValueError(f"Class order mismatch. Expected {tuple(expected_classes)}, cache has {cached_classes}")
    expected_labels = np.arange(len(expected_classes))
    present_labels = np.unique(y)
    if not np.array_equal(present_labels, expected_labels):
        raise ValueError(f"Expected labels {expected_labels.tolist()}, found {present_labels.tolist()}")
    if np.any(groups == "") or np.any(groups == "None") or np.any(groups == "nan"):
        raise ValueError(f"{group_key} contains missing/empty identifiers")

    audit = {
        "records": n,
        "unique_groups": int(np.unique(groups).size),
        "shape": list(x.shape),
        "class_counts": np.bincount(y, minlength=len(expected_classes)).tolist(),
        "median_record_mean": float(np.median(x.mean(axis=-1).ravel())),
        "median_record_std": float(np.median(x.std(axis=-1).ravel())),
    }
    print("CACHE AUDIT: " + json.dumps(audit, ensure_ascii=False), flush=True)
    return DatasetBundle(
        x=x,
        y=y,
        groups=groups,
        record_ids=record_ids,
        classes=tuple(expected_classes),
        cache_path=cache_path,
        group_key=group_key,
    )


class ECGDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        *,
        augment: bool,
        augment_config: AugmentConfig,
    ) -> None:
        self.x = x
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.cfg = augment_config

    def __len__(self) -> int:
        return len(self.indices)

    def _augment(self, signal: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        if torch.rand(()) < cfg.amplitude_probability:
            scale = torch.empty(()).uniform_(cfg.amplitude_min, cfg.amplitude_max)
            signal = signal * scale
        if cfg.max_shift_samples > 0 and torch.rand(()) < cfg.shift_probability:
            shift = int(torch.randint(-cfg.max_shift_samples, cfg.max_shift_samples + 1, ()).item())
            if shift > 0:
                signal = F.pad(signal[..., :-shift], (shift, 0))
            elif shift < 0:
                signal = F.pad(signal[..., -shift:], (0, -shift))
        if torch.rand(()) < cfg.noise_probability:
            signal = signal + cfg.noise_sigma * torch.randn_like(signal)
        return signal

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = int(self.indices[item])
        signal = torch.from_numpy(self.x[idx]).clone()
        if self.augment:
            signal = self._augment(signal)
        return signal, torch.tensor(int(self.y[idx]), dtype=torch.long)


def make_loader(
    data: DatasetBundle,
    indices: np.ndarray,
    config: TrainConfig,
    *,
    training: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        ECGDataset(data.x, data.y, indices, augment=training, augment_config=config.augmentation),
        batch_size=config.batch_size,
        shuffle=training,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )
