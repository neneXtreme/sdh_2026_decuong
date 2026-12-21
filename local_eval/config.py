"""Cau hinh dung chung cho danh gia local Baseline U-Net++ vs Proposed."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = ROOT / "datasets" / "test"
RESULTS_DIR = ROOT / "results"

CHECKPOINTS = {
    "baseline": ROOT / "models" / "baseline" / "baseline_unetpp_best_v2.pt",
    "proposed": ROOT / "models" / "proposed" / "proposed_unetplusplus_sam_dino_oneformer_v7.pt",
}

# Ten model hien thi trong log / CSV
MODEL_LABELS = {
    "baseline": "Baseline UNet++ v2",
    "proposed": "Proposed UNet++ SAM-DINO-OneFormer v7",
}

# Cac key chi dung khi train cua Proposed, duoc phep bo qua khi suy luan
PROPOSED_TRAIN_HEAD_PREFIXES = ("linear1.", "linear2.", "linear.")

DATASETS = ("CVC-300", "CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "Kvasir")
IMG_SIZE = 352
THRESHOLD = 0.5
SMOOTH = 1e-6
EVAL_ORIGINAL_RES = True
WARMUP_IMAGES = 5
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 4

VALID_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
METRIC_KEYS = ("dice", "iou", "precision", "recall", "specificity", "mae")
COUNT_KEYS = ("tp", "fp", "fn", "tn")
