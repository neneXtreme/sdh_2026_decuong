# Local evaluation — Baseline U-Net++ vs Proposed

Đánh giá local trên 5 tập test polyp, tính **Dice, IoU, Precision, Recall, Specificity, MAE**
và TP/FP/FN/TN cho từng ảnh, kèm so sánh Proposed − Baseline (Wilcoxon + paired t-test).

## Cấu trúc

```text
datasets/raw/dataset.zip                         # dữ liệu gốc (không giải nén toàn bộ)
datasets/test/<Dataset>/{images,masks}/          # 798 cặp test đã trích xuất
models/baseline/baseline_unetpp_best_v2.pt
models/proposed/proposed_unetplusplus_sam_dino_oneformer_v7.pt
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
```

## Lệnh

Dùng Python trong venv (`F:\DeCuong\.venv\Scripts\python.exe`), chạy tại `F:\DeCuong`:

```bash
# Trích dữ liệu test (chỉ cần một lần; đã chạy)
python local_eval/extract_test_data.py

# Unit test
python -m unittest discover -s local_eval/tests -t . -v

# Đánh giá đầy đủ cả 2 model (mặc định batch 16, 4 workers, AMP FP16 trên CUDA)
python -m local_eval.run_eval

# Chạy riêng 1 model / 1 phần dữ liệu
python -m local_eval.run_eval --models baseline
python -m local_eval.run_eval --models proposed --datasets CVC-300 Kvasir
python -m local_eval.run_eval --max-images 8 --batch-size 4 --num-workers 2 --results-dir <tmp>
```

Mỗi lệnh tạo một thư mục `results/runNNN_<thời điểm bắt đầu>/` mới (số run tự tăng,
không ghi đè). Tên file luôn gồm `<model>_<run_tag>_<loại>.csv` và mỗi dòng CSV có
cột `run_tag`, `model` để phân biệt model nào — lần chạy thứ mấy — lúc nào.

## Metrics

- `dice = (2TP + ε) / (2TP + FP + FN + ε)`
- `iou = (TP + ε) / (TP + FP + FN + ε)`
- `precision = (TP + ε) / (TP + FP + ε)`
- `recall = (TP + ε) / (TP + FN + ε)`
- `specificity = (TN + ε) / (TN + FP + ε)`
- `mae = mean(|sigmoid(logits) − mask|)` (trên xác suất, như guide)

Threshold = 0.5, ảnh resize 352×352, logits được bilinear về kích thước gốc trước khi
sigmoid/tính metrics (`EVAL_ORIGINAL_RES = True`). `ε = 1e-6`.
