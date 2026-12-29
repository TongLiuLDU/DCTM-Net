from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import scipy.signal as sps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSES: Tuple[str, ...] = ("SB", "SR", "AFIB", "ST", "SVT", "AF", "SA", "AT")
N_CLASSES = len(CLASSES)
LABEL_MAP = {label: label for label in CLASSES}
TARGET_LENGTH = 2500


def parse_codes(value: object) -> Dict[str, float]:
    try:
        result = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return {}
    return result if isinstance(result, dict) else {}


def mapped_labels(raw_codes: Iterable[str]) -> Tuple[str, ...]:
    return tuple(sorted({LABEL_MAP[code] for code in raw_codes if code in LABEL_MAP}, key=CLASSES.index))


def find_record(root: Path, filename: str) -> Path:
    for directory in (root / "ECGDataDenoised", root / "ECGData"):
        candidate = directory / f"{filename}.csv"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(filename)


def preprocess_lead2(signal: np.ndarray, fs: float = 500.0) -> np.ndarray:
    x = np.nan_to_num(np.asarray(signal, dtype=np.float64).reshape(-1))
    high = min(40.0, fs / 2.0 - 0.5)
    if len(x) < max(32, int(fs)) or high <= 0.5:
        raise ValueError("invalid waveform")
    sos = sps.butter(4, (0.5, high), btype="bandpass", fs=fs, output="sos")
    x = sps.sosfiltfilt(sos, x)
    x = (x - x.mean()) / (x.std() + 1e-6)
    return sps.resample(x, TARGET_LENGTH).astype(np.float32)


def build_cache(root: Path, output: Path, *, audit_only: bool = False) -> None:
    metadata_path = root / "chapman_database.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing {metadata_path}; pass --chapman-root <path>")

    metadata = pd.read_csv(metadata_path)
    audit: Dict[str, object] = {
        "dataset": "Chapman-Shaoxing",
        "task": "eight-class single-label Lead-II rhythm classification",
        "class_order": list(CLASSES),
        "input_records": int(len(metadata)),
        "excluded_no_target": 0,
        "excluded_multi_target": 0,
        "excluded_waveform_error": [],
        "grouping_note": "No patient_id exists in the public metadata. ecg_id is a unique record proxy only; this is not patient-level isolation.",
    }

    candidates: List[Dict[str, object]] = []
    for row in metadata.itertuples(index=False):
        raw_codes = parse_codes(row.scp_codes)
        labels = mapped_labels(raw_codes)
        if not labels:
            audit["excluded_no_target"] = int(audit["excluded_no_target"]) + 1
            continue
        if len(labels) != 1:
            audit["excluded_multi_target"] = int(audit["excluded_multi_target"]) + 1
            continue
        candidates.append({
            "record_id": str(row.ecg_id),
            "group_id": f"Chapman-ecg_id-{row.ecg_id}",
            "filename": str(row.filename),
            "label": labels[0],
            "raw_codes": sorted(raw_codes),
            "non_target_codes": sorted(code for code in raw_codes if code not in LABEL_MAP),
        })

    counts = Counter(str(item["label"]) for item in candidates)
    print(
        f"Chapman candidates: {len(candidates)} / {len(metadata)} "
        f"(excluded no-target={audit['excluded_no_target']}, multi-target={audit['excluded_multi_target']})",
        flush=True,
    )
    for cls in CLASSES:
        print(f"  {cls:6s}: {counts.get(cls, 0)}", flush=True)

    if audit_only:
        print("AUDIT ONLY complete; no waveforms loaded.", flush=True)
        return

    x_list: List[np.ndarray] = []
    retained: List[Dict[str, object]] = []
    for number, item in enumerate(candidates, start=1):
        try:
            signal = pd.read_csv(find_record(root, str(item["filename"])), header=None).iloc[:, 1].to_numpy(dtype=np.float64)
            x_list.append(preprocess_lead2(signal, 500.0))
            retained.append(item)
        except Exception as error:
            audit["excluded_waveform_error"].append({"record_id": item["record_id"], "error": str(error)})
        if number % 1000 == 0 or number == len(candidates):
            print(f"  processed {number}/{len(candidates)} (kept={len(retained)})", flush=True)

    if not retained:
        raise RuntimeError("No Chapman records were materialised")

    x = np.stack(x_list).astype(np.float32)[:, None, :]
    y = np.asarray([CLASSES.index(str(item["label"])) for item in retained], dtype=np.int64)
    groups = np.asarray([str(item["group_id"]) for item in retained])
    audit.update({
        "retained_records": int(len(y)),
        "unique_record_groups": int(np.unique(groups).size),
        "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=N_CLASSES).tolist())),
        "waveform_preprocessing": "Lead II; zero-phase 0.5-40 Hz Butterworth; record-wise z-score; resample to 2,500 samples",
        "label_policy": "retain exactly one of SB, SR, AFIB, ST, SVT, AF, SA, AT; exclude no-target and multi-target records",
    })

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        X_raw=x,
        y=y,
        group_id=groups,
        record_id=np.asarray([item["record_id"] for item in retained]),
        raw_codes=np.asarray(["|".join(item["raw_codes"]) for item in retained]),
        non_target_codes=np.asarray(["|".join(item["non_target_codes"]) for item in retained]),
        classes=np.asarray(CLASSES),
        audit_json=np.asarray(json.dumps(audit, ensure_ascii=False)),
    )
    output.with_suffix(".audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built eight-class Chapman cache: {output}; X={x.shape}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chapman-root", type=Path, required=True,
                        help="Path to raw Chapman-Shaoxing directory (containing chapman_database.csv and ECGDataDenoised/)")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "cache" / "chapman_rhythm8_lead2_singlelabel_v1.npz",
                        help="Output .npz cache path")
    parser.add_argument("--audit-only", action="store_true", help="Only verify CSV filtering counts without loading waveforms")
    args = parser.parse_args()
    build_cache(args.chapman_root.resolve(), args.output.resolve(), audit_only=args.audit_only)


if __name__ == "__main__":
    main()
