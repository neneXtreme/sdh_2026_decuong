# Repository Guide

Local evaluation of two polyp-segmentation models (Baseline U-Net++ vs Proposed UNet++ SAM-DINO-OneFormer v7) on five test datasets. Run all commands from `F:\DeCuong` so `local_eval.*` imports resolve. There is no packaging manifest, lockfile, linter, typecheck, or CI; dependencies are installed in the local `.venv` (gitignored). Also gitignored: `datasets/raw/`, `datasets/test/`, `models/**/*.pt`/`.pth`, `results/`, and `opencode.json` (template: `opencode.json.example`) — a fresh clone must supply data, checkpoints, and local config itself.

## Commands

- Unit tests (only `local_eval/tests/test_metrics.py`):
  `F:\DeCuong\.venv\Scripts\python.exe -m unittest discover -s local_eval/tests -t . -v`
- Full evaluation (both models, all 5 datasets, CUDA FP16 AMP, batch 16, 4 workers):
  `F:\DeCuong\.venv\Scripts\python.exe -m local_eval.run_eval`
- Focused runs / smoke tests: add `--models baseline|proposed|both`, `--datasets CVC-300 Kvasir`, `--max-images N`, `--batch-size N`, `--num-workers N`, `--no-amp`, or `--results-dir <tmp>`.
- Re-extract test data only if `datasets/test` is missing:
  `F:\DeCuong\.venv\Scripts\python.exe local_eval/extract_test_data.py`
  It streams `out/polyp_difom_ready.bin` from `datasets/raw/dataset.zip` (5.85 GB), verifies SHA256 and exact counts, and writes `datasets/test/<Dataset>/{images,masks}`. Data is already extracted (798 pairs: CVC-300 60, CVC-ClinicDB 62, CVC-ColonDB 380, ETIS-LaribPolypDB 196, Kvasir 100). Do not unpack the full zip.

## Architecture

- `local_eval/config.py`: single source of truth for paths, checkpoint mapping, dataset names, and evaluation constants (`IMG_SIZE=352`, `THRESHOLD=0.5`, `SMOOTH=1e-6`, `EVAL_ORIGINAL_RES=True`).
- `local_eval/models.py`: inference-only shared `CoreUNetPP`. Both checkpoints have the same backbone layer order/names. The proposed checkpoint has extra train heads with prefixes `linear1.`, `linear2.`, `linear.` that are skipped with `strict=False`; `evaluate.load_core_model` rejects missing keys, unexpected baseline keys, and proposed unexpected keys outside those prefixes. Renaming/reordering layers breaks checkpoint loading.
- `local_eval/evaluate.py`: loads checkpoints, runs inference, bilinearly resizes logits back to each image's original size, applies sigmoid and metrics. Paired Wilcoxon + paired t-test comparison is written only when both models run.
- `local_eval/data.py`: pairs images/masks by filename stem, resizes images to 352 with ImageNet normalization; masks binarize at 127.5 if max > 1 else 0.5. `worker_init_fn` pins cv2/torch threads to 1.
- `local_eval/run_eval.py`: CLI entrypoint; auto-selects CUDA and enables AMP FP16 + cuDNN benchmark/TF32 on GPU. `local_eval/metrics.py` and `local_eval/reporting.py` own metric formulas and run naming/CSV indexing.

## Outputs and Gotchas

- Every run creates a new `results/runNNN_YYYYMMDD_HHMMSS/` directory; numbering scans existing `runNNN_*` dirs and never overwrites. Use `--results-dir` for throwaway runs; do not edit/delete existing `results/` or checkpoints.
- Output files: `<run>/<model>/<model>_<run_tag>_{summary,per_image}.csv`, `<run>/comparison/comparison_<run_tag>_summary.csv` (both models only), `<run>/metadata.json`, and `results/runs_index.csv` (status transitions `running` -> `success`/`failed`).
- Checkpoints: `models/baseline/baseline_unetpp_best_v2.pt` and `models/proposed/proposed_unetplusplus_sam_dino_oneformer_v7.pt`.
- `local_evaluation_guide_for_baseline_proposed_models.md` is a legacy standalone guide (`eval_compare_local.py`, `.pth` files, `test_data/`); trust `README.md` and the code instead.
- Metrics are computed on original-resolution probabilities at threshold 0.5 with `smooth=1e-6`; MAE is mean `|prob - mask|`; latency excludes the first 5 images of each dataset.
- `opencode.json` (gitignored; copy from `opencode.json.example` and fill the API key) defines custom agents/permissions and denies bash `python -c *`; use `-m` module invocations or script files instead of inline `python -c`.

## Python Environment
Always use the local virtual environment at `F:\DeCuong\.venv\Scripts\python.exe` and `F:\DeCuong\.venv\Scripts\pip.exe`. Do not use global `python` or `pip`.
