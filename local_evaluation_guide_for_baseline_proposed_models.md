# Hướng dẫn chạy kiểm tra (Evaluation) 2 model trên máy Local

Vì cả hai mô hình đã huấn luyện xong và lưu best checkpoint, bạn **không cần train lại**. Quá trình kiểm tra suy luận trên máy local chỉ mất vài phút (GPU) hoặc 10–20 phút (CPU).

## 1. Chuẩn bị file và cấu trúc thư mục

Tải về máy 2 file checkpoint từ Kaggle (`/kaggle/working/`):
- `baseline_unetpp_best_v2.pth` (~35.05 MB)
- `unetplusplus_sam_dino_oneformer_v7.pth` (~41.31 MB)

Đặt chúng cùng thư mục với dữ liệu 5 tập test chuẩn (ví dụ `local_eval/`):

```text
local_eval/
├── baseline_unetpp_best_v2.pth
├── unetplusplus_sam_dino_oneformer_v7.pth
├── eval_compare_local.py
└── test_data/
    ├── CVC-300/          (chứa images/ và masks/)
    ├── CVC-ClinicDB/     (chứa images/ và masks/)
    ├── CVC-ColonDB/      (chứa images/ và masks/)
    ├── ETIS-LaribPolypDB/(chứa images/ và masks/)
    └── Kvasir/           (chứa images/ và masks/)
```

> Lưu ý: Bạn có thể dùng ảnh gốc của 5 tập test hoặc giải nén từ `polyp_difom_ready.bin` nếu bên trong có thư mục test.

## 2. Cài đặt môi trường Python

Khuyến nghị dùng môi trường ảo (venv hoặc conda):

```bash
pip install torch torchvision numpy pillow tqdm albumentations scipy
```

Kiểm tra nhanh GPU (nếu máy có NVIDIA GPU):

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 3. Tạo script đánh giá chung (`eval_compare_local.py`)

Script dưới đây sử dụng chung một lõi kiến trúc `UNetPP` (vì khi suy luận, cả `BaselineUNetPP` và `PolypDiFoMUNetPP` có kiến trúc lõi và thứ tự layer giống hệt nhau — chỉ cần bỏ qua `linear1`, `linear2`, `linear` của Proposed bằng `strict=False` khi nạp).

```python
import csv
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import albumentations as A
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image
from scipy.stats import ttest_rel, wilcoxon
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ==================== CẤU HÌNH ====================
TEST_ROOT = Path("test_data")
BASELINE_CKPT = Path("baseline_unetpp_best_v2.pth")
PROPOSED_CKPT = Path("unetplusplus_sam_dino_oneformer_v7.pth")
DATASETS = ("CVC-300", "CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "Kvasir")
IMG_SIZE = 352
THRESHOLD = 0.5
SMOOTH = 1e-6
EVAL_ORIGINAL_RES = True
OUT_SUMMARY_CSV = Path("local_eval_summary.csv")
OUT_PER_IMG_CSV = Path("local_eval_per_image.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
VALID_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


# ==================== KIẾN TRÚC LÕI U-NET++ ====================
class VGGBlock(nn.Module):
    def __init__(self, in_c: int, mid_c: int, out_c: int):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_c, mid_c, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_c)
        self.conv2 = nn.Conv2d(mid_c, out_c, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(out)))


class CoreUNetPP(nn.Module):
    def __init__(self, num_classes: int = 1, input_channels: int = 3):
        super().__init__()
        nb = [32, 64, 128, 256, 512]
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.conv0_0 = VGGBlock(input_channels, nb[0], nb[0])
        self.conv1_0 = VGGBlock(nb[0], nb[1], nb[1])
        self.conv2_0 = VGGBlock(nb[1], nb[2], nb[2])
        self.conv3_0 = VGGBlock(nb[2], nb[3], nb[3])
        self.conv4_0 = VGGBlock(nb[3], nb[4], nb[4])

        self.conv0_1 = VGGBlock(nb[0] + nb[1], nb[0], nb[0])
        self.conv1_1 = VGGBlock(nb[1] + nb[2], nb[1], nb[1])
        self.conv2_1 = VGGBlock(nb[2] + nb[3], nb[2], nb[2])
        self.conv3_1 = VGGBlock(nb[3] + nb[4], nb[3], nb[3])

        self.conv0_2 = VGGBlock(nb[0] * 2 + nb[1], nb[0], nb[0])
        self.conv1_2 = VGGBlock(nb[1] * 2 + nb[2], nb[1], nb[1])
        self.conv2_2 = VGGBlock(nb[2] * 2 + nb[3], nb[2], nb[2])

        self.conv0_3 = VGGBlock(nb[0] * 3 + nb[1], nb[0], nb[0])
        self.conv1_3 = VGGBlock(nb[1] * 3 + nb[2], nb[1], nb[1])

        self.conv0_4 = VGGBlock(nb[0] * 4 + nb[1], nb[0], nb[0])
        self.final = nn.Conv2d(nb[0], num_classes, kernel_size=1)

    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))
        return self.final(x0_4)


# ==================== TIỆN ÍCH DATASET & METRICS ====================
def find_img_mask_dirs(ds_dir: Path) -> Tuple[Path, Path]:
    img_dir = next((ds_dir / n for n in ("images", "image", "Original", "original") if (ds_dir / n).is_dir()), None)
    mask_dir = next((ds_dir / n for n in ("masks", "mask", "Ground Truth", "ground_truth", "gt") if (ds_dir / n).is_dir()), None)
    if img_dir is None or mask_dir is None:
        raise FileNotFoundError(f"Không tìm thấy thư mục images/masks trong {ds_dir}")
    return img_dir, mask_dir


def build_stem_map(directory: Path) -> Dict[str, Path]:
    mapping = {}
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
    def __init__(self, img_dir: Path, mask_dir: Path):
        self.img_dir = img_dir
        self.mask_map = build_stem_map(mask_dir)
        names = sorted(f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in VALID_EXTS)
        self.names = [f for f in names if os.path.splitext(f)[0] in self.mask_map]
        self.tf = A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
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


def compute_metrics(probs: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    preds = (probs > THRESHOLD).float()
    tp = (preds * target).sum().item()
    fp = (preds * (1.0 - target)).sum().item()
    fn = ((1.0 - preds) * target).sum().item()
    return {
        "dice": (2.0 * tp + SMOOTH) / (2.0 * tp + fp + fn + SMOOTH),
        "iou": (tp + SMOOTH) / (tp + fp + fn + SMOOTH),
        "precision": (tp + SMOOTH) / (tp + fp + SMOOTH),
        "recall": (tp + SMOOTH) / (tp + fn + SMOOTH),
        "mae": torch.abs(probs - target).mean().item(),
    }


def load_core_model(ckpt_path: Path, label: str) -> CoreUNetPP:
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = CoreUNetPP().to(DEVICE)
    # strict=False để tự động bỏ qua linear1, linear2, linear của Proposed v7 khi suy luận
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[{label}] Loaded {ckpt_path.name} | missing={missing} | ignored_train_heads={unexpected}")
    if isinstance(ckpt, dict) and "epoch" in ckpt:
        print(f"  -> meta: epoch={ckpt.get('epoch')}, phase={ckpt.get('phase')}, val_dice={ckpt.get('val_dice'):.4f}")
    model.eval()
    return model


@torch.no_grad()
def evaluate():
    models = {
        "baseline_v2": load_core_model(BASELINE_CKPT, "Baseline v2"),
        "proposed_v7": load_core_model(PROPOSED_CKPT, "Proposed v7"),
    }

    summary_rows: List[Dict[str, object]] = []
    per_img_rows: List[Dict[str, object]] = []

    print("\n" + "=" * 96)
    print(f"{'Dataset':<18} | {'N':>4} | {'Base Dice':>10} | {'Prop Dice':>10} | {'Delta':>8} | {'Wilcoxon p':>11} | {'t-test p':>10}")
    print("-" * 96)

    for ds_name in DATASETS:
        ds_dir = TEST_ROOT / ds_name
        if not ds_dir.is_dir():
            print(f"[Skip] Không thấy {ds_dir}")
            continue
        img_dir, mask_dir = find_img_mask_dirs(ds_dir)
        ds = TestDataset(img_dir, mask_dir)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

        scores: Dict[str, Dict[str, List[float]]] = {
            m: {k: [] for k in ("dice", "iou", "precision", "recall", "mae")} for m in models
        }
        latencies: Dict[str, List[float]] = {m: [] for m in models}

        for idx, batch in enumerate(tqdm(loader, desc=f"[Test] {ds_name}", leave=False)):
            x = batch["x"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            h, w = int(batch["h"].item()), int(batch["w"].item())
            name = batch["name"][0]

            row_pair = {"dataset": ds_name, "image_name": name, "orig_h": h, "orig_w": w}
            for m_name, model in models.items():
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                    logits = model(x)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                if idx >= 5:
                    latencies[m_name].append((time.perf_counter() - t0) * 1000.0)

                logits_f = logits.float()
                if EVAL_ORIGINAL_RES and logits_f.shape[2:] != (h, w):
                    logits_f = F.interpolate(logits_f, size=(h, w), mode="bilinear", align_corners=False)
                target_2d = mask[0, 0] if EVAL_ORIGINAL_RES else F.interpolate(mask, size=logits_f.shape[2:], mode="nearest")[0, 0]
                m_res = compute_metrics(torch.sigmoid(logits_f)[0, 0], target_2d)

                for k, v in m_res.items():
                    scores[m_name][k].append(v)
                    row_pair[f"{m_name}_{k}"] = v
            per_img_rows.append(row_pair)

        b_dice = np.array(scores["baseline_v2"]["dice"])
        p_dice = np.array(scores["proposed_v7"]["dice"])
        w_p = wilcoxon(p_dice, b_dice).pvalue if len(b_dice) > 1 and not np.allclose(p_dice, b_dice) else 1.0
        t_p = ttest_rel(p_dice, b_dice).pvalue if len(b_dice) > 1 and not np.allclose(p_dice, b_dice) else 1.0

        print(
            f"{ds_name:<18} | {len(ds):>4} | {b_dice.mean():>10.4f} | {p_dice.mean():>10.4f} | "
            f"{(p_dice.mean() - b_dice.mean()):>+8.4f} | {w_p:>11.4e} | {t_p:>10.4e}"
        )

        for m_name in models:
            row = {"dataset": ds_name, "model": m_name, "num_images": len(ds)}
            for k in ("dice", "iou", "precision", "recall", "mae"):
                arr = np.array(scores[m_name][k])
                row[f"{k}_mean"] = float(arr.mean())
                row[f"{k}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            row["avg_latency_ms"] = float(np.mean(latencies[m_name])) if latencies[m_name] else 0.0
            summary_rows.append(row)

    print("=" * 96)
    if summary_rows:
        with open(OUT_SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    if per_img_rows:
        with open(OUT_PER_IMG_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_img_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_img_rows)
    print(f"Đã lưu: {OUT_SUMMARY_CSV} và {OUT_PER_IMG_CSV}")


if __name__ == "__main__":
    evaluate()
```

## 4. Chạy kiểm tra và đọc kết quả

Chạy lệnh sau trong terminal:

```bash
cd local_eval
python eval_compare_local.py
```

### Kiểm tra tính hợp lệ khi script in log:
- **`Baseline v2`:** `missing=[]` và `ignored_train_heads=[]` (khớp tuyệt đối toàn bộ layer).
- **`Proposed v7`:** `missing=[]` và `ignored_train_heads` chỉ chứa các khóa bắt đầu bằng `linear1.`, `linear2.`, `linear.` (đây là các nhánh chưng cất chỉ dùng khi huấn luyện, không dùng khi suy luận).
- **Ý nghĩa thống kê:** Nếu `Wilcoxon p < 0.05` và `Delta > 0`, bạn có cơ sở khẳng định mô hình đề xuất cải thiện có ý nghĩa thống kê trên tập test đó đối với cặp checkpoint đã huấn luyện.