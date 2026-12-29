from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.signal as sps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSES: Tuple[str, ...] = ("SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE", "SVARR", "AFLT")
CLASS_SET = set(CLASSES)
CLASS_TO_INDEX = {c: i for i, c in enumerate(CLASSES)}
EXPECTED_RECORDS = 20931
EXPECTED_PATIENTS = 18226
TARGET_LENGTH = 2500


def parse_scp(value: Any) -> Dict[str, float]:
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def preprocess_lead2(x: np.ndarray, fs: float) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64).reshape(-1))
    high = min(40.0, fs / 2.0 - 0.5)
    if len(x) < max(32, int(fs)) or high <= 0.5:
        raise ValueError("invalid waveform")
    sos = sps.butter(4, (0.5, high), btype="bandpass", fs=fs, output="sos")
    x = sps.sosfiltfilt(sos, x)
    x = (x - x.mean()) / (x.std() + 1e-6)
    return sps.resample(x, TARGET_LENGTH).astype(np.float32)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_cache(ptbxl_root: Path, output: Path, *, workers: int = 8, audit_only: bool = False) -> None:
    meta_path = ptbxl_root / "ptbxl_database.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}; pass --ptbxl-root <path>")

    meta = pd.read_csv(meta_path)
    print(f"Total PTB-XL raw records: {len(meta)}", flush=True)

    candidates: List[Dict[str, Any]] = []
    excluded_no_target = 0
    excluded_multi_target = 0

    for row in meta.itertuples(index=False):
        scp_dict = parse_scp(row.scp_codes)
        hits = [k for k in scp_dict.keys() if k in CLASS_SET]
        if not hits:
            excluded_no_target += 1
            continue
        if len(hits) > 1:
            excluded_multi_target += 1
            continue
        candidates.append({
            "record_id": str(int(row.ecg_id)),
            "patient_id": str(int(row.patient_id)),
            "filename_hr": str(row.filename_hr),
            "label": hits[0],
        })

    counts = Counter(c["label"] for c in candidates)
    unique_patients = len({c["patient_id"] for c in candidates})
    print(
        f"Exact 8-class candidates: {len(candidates)} records, {unique_patients} unique patients "
        f"(excluded no-target={excluded_no_target}, multi-target={excluded_multi_target})",
        flush=True,
    )
    for cls in CLASSES:
        print(f"  {cls:6s}: {counts.get(cls, 0)}", flush=True)

    if audit_only:
        print("AUDIT ONLY complete; no waveforms loaded.", flush=True)
        return

    import wfdb

    def _load_one(item: Dict[str, Any]):
        try:
            rec = wfdb.rdrecord(str(ptbxl_root / item["filename_hr"]), physical=True)
            names = [n.upper() for n in rec.sig_name]
            if "II" not in names:
                return None, item, f"No Lead II in {names}"
            sig = rec.p_signal[:, names.index("II")]
            return preprocess_lead2(sig, float(rec.fs)), item, None
        except Exception as exc:
            return None, item, str(exc)

    print(f"\nLoading {len(candidates)} WFDB records with {workers} threads...", flush=True)
    x_list: List[np.ndarray] = []
    kept: List[Dict[str, Any]] = []
    waveform_errors: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (wave, item, err) in enumerate(pool.map(_load_one, candidates), 1):
            if err is not None:
                waveform_errors.append({"record_id": item["record_id"], "error": err})
            else:
                x_list.append(wave)
                kept.append(item)
            if i % 2000 == 0 or i == len(candidates):
                print(f"  processed {i}/{len(candidates)} (kept={len(kept)}, errors={len(waveform_errors)})", flush=True)

    if not kept:
        raise RuntimeError("No valid waveforms were loaded")

    x_arr = np.stack(x_list, axis=0)[:, None, :].astype(np.float32)
    y_arr = np.asarray([CLASS_TO_INDEX[c["label"]] for c in kept], dtype=np.int64)
    patient_arr = np.asarray([c["patient_id"] for c in kept])
    record_arr = np.asarray([c["record_id"] for c in kept])
    retained_patients = int(np.unique(patient_arr).size)

    audit = {
        "dataset": "PTB-XL",
        "task": "8-class single-label Lead-II rhythm classification (exact 1 of 8 target codes)",
        "class_order": list(CLASSES),
        "input_records": int(len(meta)),
        "excluded_no_target": int(excluded_no_target),
        "excluded_multi_target": int(excluded_multi_target),
        "excluded_waveform_error": waveform_errors,
        "retained_records": int(len(y_arr)),
        "unique_patients": retained_patients,
        "class_counts": {cls: int(np.sum(y_arr == idx)) for idx, cls in enumerate(CLASSES)},
        "waveform": "Lead II; 0.5-40Hz Butterworth (4th-order zero-phase); z-score; 2500pt resample (250 Hz)",
        "grouping": "StratifiedGroupKFold on patient_id — strict patient-level isolation",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output.with_name(output.name + ".tmp.npz")
    np.savez_compressed(
        tmp_out,
        X_raw=x_arr,
        y=y_arr,
        patient_id=patient_arr,
        record_id=record_arr,
        classes=np.asarray(CLASSES),
        audit_json=np.asarray(json.dumps(audit, ensure_ascii=False)),
    )
    tmp_out.replace(output)
    digest = sha256_file(output)
    audit["sha256"] = digest
    output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDONE! Saved: {output}", flush=True)
    print(f"Shape={x_arr.shape}, records={len(y_arr)}, unique_patients={retained_patients}, sha256={digest}", flush=True)
    if len(y_arr) != EXPECTED_RECORDS or retained_patients != EXPECTED_PATIENTS:
        print(f"WARNING: expected {EXPECTED_RECORDS} records / {EXPECTED_PATIENTS} patients; check waveform_errors.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ptbxl-root", type=Path, required=True,
                        help="Path to raw PTB-XL directory (containing ptbxl_database.csv and records500/)")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "cache" / "ptbxl_rhythm8_lead2_one_target_20931.npz",
                        help="Output .npz cache path")
    parser.add_argument("--workers", type=int, default=8, help="Number of WFDB reader threads (default 8)")
    parser.add_argument("--audit-only", action="store_true", help="Only verify CSV filtering counts without loading waveforms")
    args = parser.parse_args()
    build_cache(args.ptbxl_root.resolve(), args.output.resolve(), workers=args.workers, audit_only=args.audit_only)


if __name__ == "__main__":
    main()
