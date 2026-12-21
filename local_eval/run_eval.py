"""CLI chay danh gia local.

Vi du:
  python -m local_eval.run_eval                         # ca 2 model, 5 dataset, batch 16
  python -m local_eval.run_eval --models baseline       # chi baseline
  python -m local_eval.run_eval --max-images 8 --batch-size 4 --datasets CVC-300
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import (
    CHECKPOINTS,
    DATASETS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    EVAL_ORIGINAL_RES,
    IMG_SIZE,
    METRIC_KEYS,
    MODEL_LABELS,
    RESULTS_DIR,
    SMOOTH,
    THRESHOLD,
)
from .evaluate import evaluate_models
from .reporting import make_run_tag, update_runs_index


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Danh gia local 2 model tren 5 tap test polyp.")
    ap.add_argument(
        "--models",
        nargs="+",
        choices=["baseline", "proposed", "both"],
        default=["both"],
        help="Model can chay (mac dinh: both)",
    )
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=None, help="Chi chay mot so dataset")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--max-images", type=int, default=None, help="Gioi han so anh moi dataset (de smoke test)")
    ap.add_argument("--no-amp", action="store_true", help="Tat autocast FP16 tren CUDA")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return ap.parse_args(argv)


def resolve_models(args_models: Sequence[str]) -> List[str]:
    if "both" in args_models:
        return ["baseline", "proposed"]
    return list(dict.fromkeys(args_models))


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path(__file__).resolve().parent.parent).as_posix()
    except ValueError:
        return str(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    models_to_run = resolve_models(args.models)
    results_dir: Path = args.results_dir
    if args.batch_size < 1:
        raise ValueError("--batch-size phai >= 1")
    if args.num_workers < 0:
        raise ValueError("--num-workers phai >= 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    now = datetime.now().astimezone()
    started_at = now.isoformat(timespec="seconds")
    run_number, run_tag, run_dir = make_run_tag(results_dir, now)
    t_start = time.perf_counter()

    index_entry: Dict[str, object] = {
        "run_number": run_number,
        "run_tag": run_tag,
        "started_at": started_at,
        "finished_at": "",
        "duration_sec": "",
        "status": "running",
        "models": "+".join(models_to_run),
        "device": device.type,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_images": "",
        "results_dir": _rel(run_dir),
        "error": "",
    }
    update_runs_index(results_dir, index_entry)

    print(f"Bat dau {run_tag} | models={models_to_run} | device={device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM={props.total_memory / 2**30:.2f} GiB | sm_{props.major}{props.minor} | torch={torch.__version__} cu={torch.version.cuda}")

    try:
        result = evaluate_models(
            models_to_run=models_to_run,
            run_tag=run_tag,
            run_dir=run_dir,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=use_amp,
            datasets=args.datasets,
            max_images=args.max_images,
        )
    except Exception as exc:
        duration = time.perf_counter() - t_start
        index_entry.update(
            {
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "duration_sec": round(duration, 2),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        update_runs_index(results_dir, index_entry)
        print(f"[FAILED] {run_tag}: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise

    duration = time.perf_counter() - t_start
    finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
    dataset_counts: Dict[str, int] = result["dataset_counts"]  # type: ignore[assignment]
    total_images = sum(dataset_counts.values())

    index_entry.update(
        {
            "finished_at": finished_at,
            "duration_sec": round(duration, 2),
            "status": "success",
            "num_images": total_images,
        }
    )
    update_runs_index(results_dir, index_entry)

    metadata = {
        "run_number": run_number,
        "run_tag": run_tag,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_sec": round(duration, 2),
        "status": "success",
        "models": models_to_run,
        "model_labels": {m: MODEL_LABELS[m] for m in models_to_run},
        "checkpoints": {m: _rel(CHECKPOINTS[m]) for m in models_to_run},
        "device": {
            "type": device.type,
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
            "total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
            if device.type == "cuda"
            else None,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "img_size": IMG_SIZE,
            "threshold": THRESHOLD,
            "smooth": SMOOTH,
            "eval_original_res": EVAL_ORIGINAL_RES,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "amp_fp16": use_amp,
            "cudnn_benchmark": bool(device.type == "cuda"),
            "max_images": args.max_images,
            "metrics": list(METRIC_KEYS),
        },
        "datasets": dataset_counts,
        "total_images_evaluated": total_images,
        "load_info": result["load_info"],
    }
    with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nHoan tat {run_tag} trong {duration:.2f}s | {total_images} anh/dataset-count={dataset_counts}")
    for m in models_to_run:
        print(f"  {m}: {_rel(run_dir / m / f'{m}_{run_tag}_summary.csv')}")
        print(f"         {_rel(run_dir / m / f'{m}_{run_tag}_per_image.csv')}")
    if "baseline" in models_to_run and "proposed" in models_to_run:
        print(f"  comparison: {_rel(run_dir / 'comparison' / f'comparison_{run_tag}_summary.csv')}")
    print(f"  index: {_rel(results_dir / 'runs_index.csv')}")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
