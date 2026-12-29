# DCTM-Net: Single-Lead Arrhythmia Classification Integrating Differential Dynamics and Cross-Branch Temporal Mixing

Official modular PyTorch implementation of **DCTM-Net** (670,760 parameters) for single-lead (Lead II) 8-class ECG rhythm classification on Chapman–Shaoxing (10,615 records) and PTB-XL (20,931 records / 18,226 patients).

## Repository Structure

```text
.
├── README.md                       # Usage instructions
├── requirements.txt                # Dependencies
├── train.py                        # Training and evaluation entrypoint
├── scripts/
│   ├── build_chapman_cache.py      # Chapman preprocessing
│   └── build_ptbxl_cache.py        # PTB-XL preprocessing
└── dctmnet/
    ├── __init__.py                 # Package initialization
    ├── config.py                   # Experiment settings
    ├── models.py                   # Model definitions
    ├── data.py                     # Data loading and augmentation
    ├── splits.py                   # Cross-validation splits
    ├── trainer.py                  # Training and evaluation
    ├── metrics.py                  # Metrics and result summaries
    └── utils.py                    # Utility functions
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
