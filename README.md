# DCTM-Net: Single-Lead Arrhythmia Classification Integrating Differential Dynamics and Cross-Branch Temporal Mixing

Official modular PyTorch implementation of **DCTM-Net** (670,760 parameters) for single-lead (Lead II) 8-class ECG rhythm classification on Chapman–Shaoxing (10,615 records) and PTB-XL (20,931 records / 18,226 patients).

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── train.py                         # CLI training & nested 5-fold CV evaluation entrypoint
├── scripts/
│   ├── build_chapman_cache.py       # Chapman-Shaoxing Lead-II preprocessing (10,615 records)
│   └── build_ptbxl_cache.py         # PTB-XL exact-8-target Lead-II preprocessing (20,931 records)
└── dctmnet/
    ├── __init__.py
    ├── config.py                    # TrainConfig, AugmentConfig, dataset specs & constants
    ├── models.py                    # DCTMResidualBlock, CBTM_Standard, DCTMNet, make_dctm
    ├── data.py                      # Cache validation, ECGDataset, augmentations & DataLoader
    ├── splits.py                    # StratifiedGroupKFold nested 5-fold splits & leakage checks
    ├── trainer.py                   # ModelEMA, class weights, training loop & 5-fold CV engine
    ├── metrics.py                   # Classification metrics & CSV/Markdown summary reporting
    └── utils.py                     # Seeding, SHA-256 hashing & atomic I/O helpers
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

Place the official raw datasets under `data/chapman/` and/or `data/ptbxl/` (see `data/README.md`), then run:

```bash
# Chapman-Shaoxing (10,615 records, 8 classes)
python -u train.py --dataset chapman

# PTB-XL (20,931 records / 18,226 patients, 8 classes)
python -u train.py --dataset ptbxl
```
