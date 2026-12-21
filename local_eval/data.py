"""Dataset va collate cho danh gia o do phan giai goc."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from .config import IMG_SIZE, VALID_EXTS


def find_img_mask_dirs(ds_dir: Path) -> Tuple[Path, Path]:
    img_dir = next((ds_dir / n for n in ("images", "image", "Original", "original") if (ds_dir / n).is_dir()), None)
    mask_dir = next(
        (ds_dir / n for n in ("masks", "mask", "Ground Truth", "ground_truth", "gt") if (ds_dir / n).is_dir()),
        None,
    )
    if img_dir is None or mask_dir is None:
        raise FileNotFoundError(f"Khong tim thay thu muc images/masks trong {ds_dir}")
    return img_dir, mask_dir


def build_stem_map(directory: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for entry in os.scandir(directory):
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in VALID_EXTS:
            stem = os.path.splitext(entry.name)[0]
            if stem not in mapping:
                mapping[stem] = Path(entry.path)
    return mapping


def safe_binarize(mask_arr: np.ndarray) -> np.ndarray:
    thresh = 127.5 if mask_arr.max() > 1.0 else 0.5
    return (mask_arr > thresh).astype(np.float32)


class TestDataset(Dataset):
    def __init__(self, img_dir: Path, mask_dir: Path, img_size: int = IMG_SIZE, max_images: Optional[int] = None):
        self.img_dir = img_dir
        self.mask_map = build_stem_map(mask_dir)
        names = sorted(f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in VALID_EXTS)
        self.names = [f for f in names if os.path.splitext(f)[0] in self.mask_map]
        if max_images is not None:
            self.names = self.names[:max_images]
        if not self.names:
            raise RuntimeError(f"Khong co cap anh/mask nao trong {img_dir} va {mask_dir}")
        self.img_size = img_size
        self.tf = A.Compose(
            [
                A.Resize(img_size, img_size),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        stem = os.path.splitext(name)[0]
        with Image.open(self.img_dir / name) as im:
            img = np.array(im.convert("RGB"))
        with Image.open(self.mask_map[stem]) as mk:
            mask = safe_binarize(np.array(mk.convert("L")))
        return {
            "x": self.tf(image=img)["image"],
            "mask": torch.from_numpy(mask).unsqueeze(0),
            "h": mask.shape[0],
            "w": mask.shape[1],
            "name": name,
        }


def collate_eval(batch: List[dict]) -> dict:
    """Stack anh da resize co dinh, giu mask goc thanh list (khop kich thuoc khac nhau)."""
    return {
        "x": torch.stack([b["x"] for b in batch]),
        "masks": [b["mask"] for b in batch],
        "hs": [int(b["h"]) for b in batch],
        "ws": [int(b["w"]) for b in batch],
        "names": [b["name"] for b in batch],
    }


def worker_init_fn(worker_id: int) -> None:
    """Tranh tranh chap thread: moi worker xu ly 1 thread OpenCV / torch CPU."""
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass
    torch.set_num_threads(1)
