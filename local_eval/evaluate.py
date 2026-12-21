"""Nap checkpoint, chay suy luan tren 5 tap test va ghi ket qua cho tung model."""
from __future__ import annotations

import contextlib
import math
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel, wilcoxon
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import (
    CHECKPOINTS,
    DATA_ROOT,
    DATASETS,
    EVAL_ORIGINAL_RES,
    METRIC_KEYS,
    MODEL_LABELS,
    PROPOSED_TRAIN_HEAD_PREFIXES,
    SMOOTH,
    THRESHOLD,
    WARMUP_IMAGES,
)
from .data import TestDataset, collate_eval, find_img_mask_dirs, worker_init_fn
from .metrics import compute_metrics
from .models import CoreUNetPP
from .reporting import write_csv


def _amp_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def load_core_model(model_key: str, ckpt_path: Path, device: torch.device) -> Tuple[CoreUNetPP, Dict[str, object]]:
    label = MODEL_LABELS[model_key]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Khong thay checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint {ckpt_path} khong phai state_dict hop le")

    model = CoreUNetPP().to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = list(missing)
    unexpected = list(unexpected)

    if missing:
        raise RuntimeError(f"[{label}] Thieu {len(missing)} khoa trong checkpoint: {missing[:10]}")
    if model_key == "baseline":
        if unexpected:
            raise RuntimeError(f"[{label}] Co khoa la trong checkpoint baseline: {unexpected[:10]}")
    else:
        bad = [k for k in unexpected if not k.startswith(PROPOSED_TRAIN_HEAD_PREFIXES)]
        if bad:
            raise RuntimeError(f"[{label}] Khoa la khong thuoc nhom train-head cho phep: {bad[:10]}")

    epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
    phase = ckpt.get("phase") if isinstance(ckpt, dict) else None
    val_dice = ckpt.get("val_dice") if isinstance(ckpt, dict) else None
    val_dice_f = float(val_dice) if isinstance(val_dice, (int, float)) else None
    print(f"[{label}] Loaded {ckpt_path.name} | missing={missing} | ignored_train_heads={unexpected}")
    print(f"  -> meta: epoch={epoch}, phase={phase}, val_dice={val_dice_f if val_dice_f is None else round(val_dice_f, 4)}")
    model.eval()
    info = {
        "checkpoint": str(ckpt_path),
        "label": label,
        "missing": missing,
        "ignored_train_heads": unexpected,
        "epoch": epoch if isinstance(epoch, (int, float, str)) else None,
        "phase": phase if isinstance(phase, (str, int, float)) else None,
        "val_dice": val_dice_f,
    }
    return model, info


def _paired_test_pvalues(proposed_vals: np.ndarray, baseline_vals: np.ndarray) -> Tuple[float, float]:
    if len(proposed_vals) < 2 or np.allclose(proposed_vals, baseline_vals):
        return float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            w_p = float(wilcoxon(proposed_vals, baseline_vals).pvalue)
        except Exception:
            w_p = float("nan")
        try:
            t_p = float(ttest_rel(proposed_vals, baseline_vals).pvalue)
        except Exception:
            t_p = float("nan")
    return w_p, t_p


def build_comparison(per_image: Dict[str, List[dict]], run_tag: str) -> List[dict]:
    rows: List[dict] = []
    for ds_name in DATASETS:
        b_rows = [r for r in per_image.get("baseline", []) if r["dataset"] == ds_name]
        p_rows = [r for r in per_image.get("proposed", []) if r["dataset"] == ds_name]
        if not b_rows or not p_rows:
            continue
        p_map = {r["image_name"]: r for r in p_rows}
        paired = [(b, p_map[b["image_name"]]) for b in b_rows if b["image_name"] in p_map]
        if not paired:
            continue
        row: Dict[str, object] = {"run_tag": run_tag, "dataset": ds_name, "num_images": len(paired)}
        for k in METRIC_KEYS:
            b_arr = np.array([b[k] for b, _ in paired], dtype=float)
            p_arr = np.array([p[k] for _, p in paired], dtype=float)
            w_p, t_p = _paired_test_pvalues(p_arr, b_arr)
            row[f"baseline_{k}_mean"] = float(b_arr.mean())
            row[f"proposed_{k}_mean"] = float(p_arr.mean())
            row[f"delta_{k}"] = float(p_arr.mean() - b_arr.mean())
            row[f"wilcoxon_p_{k}"] = w_p
            row[f"ttest_p_{k}"] = t_p
        rows.append(row)
    return rows


def _make_loader(ds: TestDataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_eval,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(ds, **kwargs)


def evaluate_models(
    models_to_run: Sequence[str],
    run_tag: str,
    run_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool = True,
    datasets: Optional[Sequence[str]] = None,
    max_images: Optional[int] = None,
) -> Dict[str, object]:
    run_models = list(dict.fromkeys(models_to_run))
    selected_ds = list(datasets) if datasets else list(DATASETS)

    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(
            f"Khong thay thu muc du lieu test {DATA_ROOT}. Chay local_eval/extract_test_data.py truoc."
        )

    models: Dict[str, CoreUNetPP] = {}
    load_info: Dict[str, dict] = {}
    for m_name in run_models:
        models[m_name], load_info[m_name] = load_core_model(m_name, CHECKPOINTS[m_name], device)

    summary_rows: Dict[str, List[dict]] = {m: [] for m in run_models}
    per_image_rows: Dict[str, List[dict]] = {m: [] for m in run_models}
    dataset_counts: Dict[str, int] = {}

    print("\n" + "=" * 104)
    print(f"Run: {run_tag} | device={device.type} | amp={use_amp and device.type == 'cuda'} | batch_size={batch_size} | workers={num_workers}")
    print("=" * 104)

    with torch.inference_mode():
        for ds_name in selected_ds:
            ds_dir = DATA_ROOT / ds_name
            if not ds_dir.is_dir():
                print(f"[Skip] Khong thay {ds_dir}")
                continue
            img_dir, mask_dir = find_img_mask_dirs(ds_dir)
            ds = TestDataset(img_dir, mask_dir, max_images=max_images)
            loader = _make_loader(ds, batch_size, num_workers, device)
            dataset_counts[ds_name] = len(ds)

            ds_scores: Dict[str, Dict[str, List[float]]] = {
                m: {k: [] for k in METRIC_KEYS} for m in run_models
            }
            ds_latencies: Dict[str, List[float]] = {m: [] for m in run_models}
            seen_idx = 0

            for batch in tqdm(loader, desc=f"[{ds_name}]", leave=False):
                x = batch["x"].to(device, non_blocking=True)
                masks = batch["masks"]
                hs = batch["hs"]
                ws = batch["ws"]
                names = batch["names"]
                n_batch = len(names)

                for m_name in run_models:
                    model = models[m_name]
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with _amp_ctx(device, use_amp):
                        logits = model(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    logits_f = logits.float()

                    for i in range(n_batch):
                        h, w = hs[i], ws[i]
                        lf = logits_f[i : i + 1]
                        if EVAL_ORIGINAL_RES and tuple(lf.shape[2:]) != (h, w):
                            lf = F.interpolate(lf, size=(h, w), mode="bilinear", align_corners=False)
                        probs = torch.sigmoid(lf)[0, 0]
                        target = masks[i][0].to(device=device, dtype=torch.float32)
                        res = compute_metrics(probs, target, threshold=THRESHOLD, smooth=SMOOTH)

                        global_idx = seen_idx + i
                        lat = elapsed_ms / n_batch if global_idx >= WARMUP_IMAGES else float("nan")
                        if not math.isnan(lat):
                            ds_latencies[m_name].append(lat)

                        row: Dict[str, object] = {
                            "run_tag": run_tag,
                            "model": m_name,
                            "dataset": ds_name,
                            "image_name": names[i],
                            "orig_h": h,
                            "orig_w": w,
                        }
                        for k in METRIC_KEYS:
                            row[k] = float(res[k])
                            ds_scores[m_name][k].append(float(res[k]))
                        for k in ("tp", "fp", "fn", "tn"):
                            row[k] = int(res[k])
                        row["latency_ms"] = lat
                        per_image_rows[m_name].append(row)

                seen_idx += n_batch

            for m_name in run_models:
                row = {
                    "run_tag": run_tag,
                    "model": m_name,
                    "dataset": ds_name,
                    "num_images": len(ds),
                }
                for k in METRIC_KEYS:
                    arr = np.array(ds_scores[m_name][k], dtype=float)
                    row[f"{k}_mean"] = float(arr.mean())
                    row[f"{k}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                lats = ds_latencies[m_name]
                row["avg_latency_ms"] = float(np.mean(lats)) if lats else float("nan")
                summary_rows[m_name].append(row)

                print(
                    f"{ds_name:<18} | {m_name:<8} | N={len(ds):<4} | Dice={row['dice_mean']:.4f} "
                    f"| IoU={row['iou_mean']:.4f} | Prec={row['precision_mean']:.4f} "
                    f"| Rec={row['recall_mean']:.4f} | Spec={row['specificity_mean']:.4f} "
                    f"| MAE={row['mae_mean']:.4f}"
                )

    # Ghi CSV cho tung model: results/<run_tag>/<model>/<model>_<run_tag>_{summary,per_image}.csv
    for m_name in run_models:
        model_dir = run_dir / m_name
        write_csv(model_dir / f"{m_name}_{run_tag}_summary.csv", summary_rows[m_name])
        write_csv(model_dir / f"{m_name}_{run_tag}_per_image.csv", per_image_rows[m_name])

    comparison_rows: List[dict] = []
    if "baseline" in run_models and "proposed" in run_models:
        comparison_rows = build_comparison(per_image_rows, run_tag)
        write_csv(run_dir / "comparison" / f"comparison_{run_tag}_summary.csv", comparison_rows)
        if comparison_rows:
            print("\nSo sanh Proposed - Baseline (Dice):")
            print(f"{'Dataset':<18} | {'N':>4} | {'Base':>8} | {'Prop':>8} | {'Delta':>8} | {'Wilcoxon p':>11} | {'t-test p':>10}")
            for r in comparison_rows:
                print(
                    f"{r['dataset']:<18} | {r['num_images']:>4} | {r['baseline_dice_mean']:>8.4f} | "
                    f"{r['proposed_dice_mean']:>8.4f} | {r['delta_dice']:>+8.4f} | "
                    f"{r['wilcoxon_p_dice']:>11.4e} | {r['ttest_p_dice']:>10.4e}"
                )

    return {
        "load_info": load_info,
        "summary": summary_rows,
        "per_image": per_image_rows,
        "comparison": comparison_rows,
        "dataset_counts": dataset_counts,
    }
