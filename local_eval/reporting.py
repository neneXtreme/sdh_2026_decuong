"""Dat ten lan chay va ghi ket qua CSV / runs_index.csv."""
from __future__ import annotations

import csv
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

RUN_DIR_RE = re.compile(r"^run(\d+)_")

INDEX_COLUMNS = [
    "run_number",
    "run_tag",
    "started_at",
    "finished_at",
    "duration_sec",
    "status",
    "models",
    "device",
    "batch_size",
    "num_workers",
    "num_images",
    "results_dir",
    "error",
]


def make_run_tag(results_dir: Path, now: datetime) -> tuple[int, str, Path]:
    """Cap so run ke tiep (quet thu muc runNNN_* da co) va tao thu muc run moi.

    Ten: runNNN_YYYYMMDD_HHMMSS (thoi diem bat dau, gio local).
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for entry in results_dir.iterdir():
        if entry.is_dir():
            m = RUN_DIR_RE.match(entry.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    run_number = max_num + 1
    run_tag = f"run{run_number:03d}_{now.strftime('%Y%m%d_%H%M%S')}"
    run_dir = results_dir / run_tag
    if run_dir.exists():
        raise FileExistsError(f"Thu muc run da ton tai: {run_dir}")
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_number, run_tag, run_dir


def _clean_value(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return ""
    return v


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _clean_value(row.get(k, "")) for k in fieldnames})


def update_runs_index(results_dir: Path, entry: Dict[str, object]) -> Path:
    """Ghi/cap nhat 1 dong cho moi run_tag trong results/runs_index.csv."""
    index_path = results_dir / "runs_index.csv"
    rows: List[Dict[str, str]] = []
    if index_path.is_file():
        with open(index_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append({k: row.get(k, "") for k in INDEX_COLUMNS})
    new_row = {k: "" if entry.get(k) is None else str(_clean_value(entry.get(k))) for k in INDEX_COLUMNS}
    run_tag = new_row["run_tag"]
    replaced = False
    for i, row in enumerate(rows):
        if row.get("run_tag") == run_tag:
            rows[i] = new_row
            replaced = True
            break
    if not replaced:
        rows.append(new_row)
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return index_path
