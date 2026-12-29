from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHAPMAN_CLASSES: Tuple[str, ...] = ("SB", "SR", "AFIB", "ST", "SVT", "AF", "SA", "AT")
PTBXL_CLASSES: Tuple[str, ...] = ("SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE", "SVARR", "AFLT")

DATASET_SPECS = {
    "chapman": {
        "classes": CHAPMAN_CLASSES,
        "group_key": "group_id",
        "expected_samples": 10615,
        "cache_filename": "chapman_rhythm8_lead2_singlelabel_v1.npz",
    },
    "ptbxl": {
        "classes": PTBXL_CLASSES,
        "group_key": "patient_id",
        "expected_samples": 20931,
        "cache_filename": "ptbxl_rhythm8_lead2_one_target_20931.npz",
    },
}

PROTOCOL = "nested_grouped_inner_holdout_configurable_seed_v1"
SCORE_ROLE = "outer_test_not_used_for_checkpoint_or_hyperparameter_selection"
METRICS = ("macro_auc", "macro_f1", "accuracy", "balanced_accuracy")
METRIC_HEADERS = (
    ("macro_auc", "Macro AUC (%)"),
    ("macro_f1", "Macro F1 (%)"),
    ("accuracy", "Accuracy (%)"),
    ("balanced_accuracy", "Balanced Acc (%)"),
)


@dataclass(frozen=True)
class AugmentConfig:
    amplitude_probability: float = 0.50
    amplitude_min: float = 0.90
    amplitude_max: float = 1.10
    shift_probability: float = 0.50
    max_shift_samples: int = 50
    noise_probability: float = 0.40
    noise_sigma: float = 0.015


@dataclass(frozen=True)
class TrainConfig:
    tau: int = 8
    epochs: int = 50
    batch_size: int = 128
    lr: float = 0.0015
    weight_decay: float = 0.001
    outer_folds: int = 5
    inner_folds: int = 5
    inner_validation_fold: int = 1
    early_stopping_patience: int = 10
    early_stopping_min_epochs: int = 10
    split_seed: int = 42
    train_seed: int = 1
    num_workers: int = 0
    use_amp: bool = False
    max_class_weight: float = 10.0
    label_smoothing: float = 0.05
    ema_decay: float = 0.995
    augmentation: AugmentConfig = AugmentConfig()

    def __post_init__(self) -> None:
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")


@dataclass(frozen=True)
class DatasetBundle:
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    record_ids: np.ndarray
    classes: Tuple[str, ...]
    cache_path: Path
    group_key: str
