# Local evaluation — Baseline U-Net++ vs Proposed

Đánh giá local trên 5 tập test polyp, tính **Dice, IoU, Precision, Recall, Specificity, MAE**
và TP/FP/FN/TN cho từng ảnh, kèm so sánh Proposed − Baseline (Wilcoxon + paired t-test).

> Lưu ý: `datasets/`, `models/**/*.pt`, `results/` và `opencode.json` bị loại khỏi Git (xem `.gitignore`).
> Khi clone repo, cần tự chuẩn bị `datasets/raw/dataset.zip` và 2 checkpoint trong `models/`
> (và copy `opencode.json.example` → `opencode.json` nếu dùng OpenCode). Guide
> `local_evaluation_guide_for_baseline_proposed_models.md` là bản cũ standalone (`eval_compare_local.py`,
> `.pth`, `test_data/`); hãy dùng README này và code trong `local_eval/`.

## Cấu trúc

```text
datasets/raw/dataset.zip                         # dữ liệu gốc (không giải nén toàn bộ)
datasets/test/<Dataset>/{images,masks}/          # 798 cặp test đã trích xuất
models/baseline/baseline_unetpp_best_v2.pt
models/proposed/proposed_unetplusplus_sam_dino_oneformer_v7.pt
local_evaluation_baseline_vs_proposed.ipynb      # notebook đánh giá full 798 ảnh + biểu đồ + qualitative
quick_qualitative_baseline_vs_proposed.ipynb     # notebook xem nhanh 6 ca cực trị từ full run mới nhất
local_eval/
  extract_test_data.py   # trích chọn lọc test_* từ dataset.zip (stream tar, kiểm tra SHA256)
  config.py              # đường dẫn, tham số, tên model, metrics
  models.py              # CoreUNetPP dùng chung khi suy luận
  data.py                # TestDataset + collate giữ mask gốc
  metrics.py             # công thức metrics
  evaluate.py            # nạp checkpoint, suy luận, ghi CSV
  reporting.py           # đặt tên run, ghi runs_index.csv
  run_eval.py            # CLI chính
  tests/test_metrics.py  # unit test metrics + tên run
results/
  runs_index.csv
  runNNN_YYYYMMDD_HHMMSS/
    metadata.json
    baseline/baseline_<run>_{summary,per_image}.csv
    proposed/proposed_<run>_{summary,per_image}.csv
    comparison/comparison_<run>_summary.csv
    figures/{metrics_by_dataset_bars,dice_boxplot_by_dataset,qualitative_grid_6_cases}.png
quick_results/<timestamp>/                       # đầu ra notebook quick (PNG 6 ca + quick_cases_summary.csv)
```

## Lệnh

Dùng Python trong venv (`F:\DeCuong\.venv\Scripts\python.exe`, không dùng `python` toàn cục), chạy tại `F:\DeCuong`:

```bash
# Trích dữ liệu test (chỉ cần một lần; đã chạy)
F:/DeCuong/.venv/Scripts/python.exe local_eval/extract_test_data.py

# Unit test
F:/DeCuong/.venv/Scripts/python.exe -m unittest discover -s local_eval/tests -t . -v

# Đánh giá đầy đủ cả 2 model (mặc định batch 16, 4 workers, AMP FP16 trên CUDA)
F:/DeCuong/.venv/Scripts/python.exe -m local_eval.run_eval

# Chạy riêng 1 model / 1 phần dữ liệu
F:/DeCuong/.venv/Scripts/python.exe -m local_eval.run_eval --models baseline
F:/DeCuong/.venv/Scripts/python.exe -m local_eval.run_eval --models proposed --datasets CVC-300 Kvasir
F:/DeCuong/.venv/Scripts/python.exe -m local_eval.run_eval --max-images 8 --batch-size 4 --num-workers 2 --results-dir <tmp>
```

Mỗi lệnh tạo một thư mục `results/runNNN_<thời điểm bắt đầu>/` mới (số run tự tăng,
không ghi đè). Tên file luôn gồm `<model>_<run_tag>_<loại>.csv` và mỗi dòng CSV có
cột `run_tag`, `model` để phân biệt model nào — lần chạy thứ mấy — lúc nào.

### Jupyter Notebook (đã chạy sẵn kèm outputs)

- `local_evaluation_baseline_vs_proposed.ipynb`: chạy full 798 ảnh × 2 model, xuất
  `results/runNNN_<timestamp>/` **cùng định dạng CSV/JSON với CLI** (thêm `figures/`),
  cập nhật `results/runs_index.csv`; có bar chart, box plot và grid 6 ca qualitative.
- `quick_qualitative_baseline_vs_proposed.ipynb`: đọc `per_image` CSV của full run mới
  nhất, chọn 6 ca cực trị (2 tốt, 2 tệ, Proposed thắng đậm, Baseline thắng đậm), chỉ
  inference lại 6 ảnh đó và xuất `quick_results/<timestamp>/` (không ghi vào `results/`).

Chọn kernel/interpreter `F:\DeCuong\.venv\Scripts\python.exe` rồi **Run All** trong VS Code/Jupyter,
hoặc chạy headless từ root:

```bash
F:/DeCuong/.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace local_evaluation_baseline_vs_proposed.ipynb
F:/DeCuong/.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace quick_qualitative_baseline_vs_proposed.ipynb
```

## Metrics

- `dice = (2TP + ε) / (2TP + FP + FN + ε)`
- `iou = (TP + ε) / (TP + FP + FN + ε)`
- `precision = (TP + ε) / (TP + FP + ε)`
- `recall = (TP + ε) / (TP + FN + ε)`
- `specificity = (TN + ε) / (TN + FP + ε)`
- `mae = mean(|sigmoid(logits) − mask|)` (trên xác suất, như guide)

Threshold = 0.5, ảnh resize 352×352, logits được bilinear về kích thước gốc trước khi
sigmoid/tính metrics (`EVAL_ORIGINAL_RES = True`). `ε = 1e-6`.
