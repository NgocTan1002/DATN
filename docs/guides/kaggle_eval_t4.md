# Hướng dẫn chấm điểm XLS-R trên Kaggle T4 theo cấp phép (D037 mục 3)

Tài liệu này mô tả phương án dự phòng **Kaggle T4** khi Google Colab L4 không khả dụng (ghi nhận ngày 27/11/2026). **Chưa có thao tác ghi nào lên Kaggle** trong bước chuẩn bị `KAGGLE-EVAL-01`; mọi lệnh ghi dataset, đẩy kernel hay tải `test-full` chỉ được chạy ở `KAGGLE-EVAL-02` trở đi khi có xác nhận riêng của người dùng.

## 1. Điều kiện áp dụng theo D037 mục 3

- `B0-v2` (×1 và ×2) luôn chấm trên CPU máy cục bộ; runner Kaggle từ chối mọi mô hình họ `B0-v2` / `B0-v2-scale2`.
- `X0`, `X1`, `X1R` và `X1 ×2` có thể chuyển sang Kaggle T4 khi Colab L4 không khả dụng, nhưng:
  1. Phải chạy **kiểm dev-full trên Kaggle T4** với checkpoint tham chiếu (`X1-L8-lr3e-5-seed2026`) để xác nhận tương đương/tái tạo mới trước khi dùng T4 cho `test-full`.
  2. Ba seed của cùng một mô hình ở cùng quy mô dữ liệu phải chấm trên **cùng một loại GPU** (không trộn L4 và T4 trong cùng bộ 3 seed).
  3. Khi dùng Kaggle T4 cho `test-full`, việc upload `closed_test_full_v1` lên Kaggle cần **xác nhận riêng của người dùng** và chỉ thực hiện sau khi mở cổng (`test_gate_open=true`).
- Môi trường Kaggle T4 đã xác minh từ log huấn luyện X1 scale2 (Python `3.13.16`, `torch 2.11.0+cu130`, `CUDA 13.0`, `transformers 4.57.6`, `numpy 2.1.3`, GPU `Tesla T4`) khớp bộ hằng khóa của `scripts/evaluate_full_split.py::check_device`. Evaluator giữ nguyên, tự tắt TF32 (`cuda_matmul_allow_tf32=false`, `cudnn_allow_tf32=false`) trước khi nạp mô hình.
- Trong `kernel-metadata.json`, trường `machine_shape` đặt `"NvidiaTeslaT4"` cho cả cấu hình 1 GPU và 2 GPU (`assignments` chỉ hỗ trợ 1 hoặc 2 khóa GPU) để tránh Kaggle cấp nhầm GPU khác (ví dụ P100).

## 2. Danh sách dataset cho kiểm dev (`dev-full`)

### Dataset dùng lại (đã có trên Kaggle)

| Dataset | Nội dung chính | Ghi chú |
|---|---|---|
| `ngctnnguyn1111/doanttnt-t14-packed` | `closed_dev_full_v1/{index.csv,metadata.json,waveforms.f32}` | Thiếu manifest `.csv`, nên manifest dev đặt trong `doanttnt-eval-source` |
| `ngctnnguyn1111/doanttnt-t14-weights` | `config.json`, `preprocessor_config.json`, `pytorch_model.bin` | Trọng số pretrained XLS-R 300M đặt ở gốc dataset |
| `ngctnnguyn1111/doanttnt-t14-offline-deps` | `offline_manifest.json`, `wheels/` (`transformers==4.57.6`, `huggingface-hub==0.36.2`, `tokenizers==0.22.2`) | Bootstrap cài offline bằng `venv(..., system_site_packages=True)` + `pip --no-index` |

### Dataset tạo mới từ `.kaggle/eval-t4/bundles/` (chưa upload)

Số liệu dưới đây trích từ `eval_manifest.json` và `bundle_manifest.json` sau bước `verify`:

| Thư mục cục bộ | Dataset Kaggle dự kiến | Số file | Dung lượng (byte) | SHA-256 manifest |
|---|---|---:|---:|---|
| `.kaggle/eval-t4/bundles/eval_source` | `ngctnnguyn1111/doanttnt-eval-source` | 97 | 11,374,442 | `1adfc1e4bfc2fd28500940a595c7c453c44b408781665d40625f3ae868989093` |
| `.kaggle/eval-t4/bundles/eval_dev_ckpt` | `ngctnnguyn1111/doanttnt-eval-dev-ckpt` | 2 | 1,285,473,695 | `b7b8aff65e929d3b2435540e3d7bee8fc5d9f6d5af35ca217b5205e75fad8138` |
| `.kaggle/eval-t4/bundles/eval_permit_dev` | `ngctnnguyn1111/doanttnt-eval-permit-dev` | 1 | 1,044 | `f2883cdc32a8d69faf78a0d44c48bc813d58d1b417a6956dfab1d1097a7e72f3` |

Ghi chú nội dung từng bundle:
- `eval_source`: `scripts/`, `src/`, `configs/`, 3 registry chính thức (`reports/model_registry_{v1,x1r,scale2}.json`), `colab/xlsr_colab_entry.py` (SHA `d287ad48...` từ `DoAnTTNT-xlsr`), `data/manifests/closed_dev_full_v1.csv` (khớp `dev.manifest_sha256`), `eval_manifest.json`, `dataset-metadata.json`.
- `eval_dev_ckpt`: giữ nguyên cây tương đối của `X1-L8-lr3e-5-seed2026` gồm `checkpoint.pt` và `source_report` (`xlsr_X1-L8-lr3e-5_seed2026.json`) để evaluator chạy khối `reproduction`.
- `eval_permit_dev`: `permit_dev_x1_seed2026.json` (`permit_sha256`: `442afb4663626282acbd6ae3d9417e3a6eb0e4937bd3def1879ca200a3d03a83`).

## 3. Lệnh Kaggle CLI dự kiến cho KAGGLE-EVAL-02 (**CHƯA CHẠY**)

> [!IMPORTANT]
> Toàn bộ lệnh dưới đây **chỉ là tham khảo cho nhiệm vụ KAGGLE-EVAL-02** và **CHƯA ĐƯỢC CHẠY**. Mỗi thao tác ghi (`datasets create/version`, `kernels push`, upload `test-full`) cần xác nhận riêng của người dùng trong cuộc trò chuyện.

1. Tạo 3 dataset private cho kiểm dev (chỉ khi người dùng duyệt):

```powershell
kaggle datasets create -p .kaggle/eval-t4/bundles/eval_source --dir-mode zip
kaggle datasets create -p .kaggle/eval-t4/bundles/eval_dev_ckpt --dir-mode zip
kaggle datasets create -p .kaggle/eval-t4/bundles/eval_permit_dev --dir-mode zip
```

2. Đợi cả 3 dataset ở trạng thái `ready`, sau đó push kernel kiểm dev (đã nhúng cấu hình ở `.kaggle/eval-t4/prepared/dev_x1_seed2026/`):

```powershell
kaggle kernels push -p .kaggle/eval-t4/prepared/dev_x1_seed2026
```

3. Theo dõi trạng thái và tải output (chỉ đọc):

```powershell
kaggle kernels status ngctnnguyn1111/doanttnt-eval-t4
kaggle kernels output ngctnnguyn1111/doanttnt-eval-t4 -p .cache/kaggle_eval02_dev_out --force --file-pattern "^out/" --page-size 200
```

4. Kiểm SHA các file tải về bằng script Python cục bộ (`hashlib.sha256`), đối chiếu từng file trong `out/results/` với `out/kaggle_eval_report.json`, kiểm `out/pip_freeze.txt` và `out/gpu0/run.log`.

## 4. Tiêu chí đạt của kiểm dev (D033 mục 4 & D034)

Một lần kiểm dev trên Kaggle T4 đạt khi đồng thời thỏa mãn trong `out/results/dev__X1-L8-lr3e-5-seed2026__original.json` và `out/kaggle_eval_report.json`:
1. `complete == true`, `use_test == false`, `samples == 38777`, `versions` khớp `2.11.0+cu130` / CUDA `13.0` / `transformers 4.57.6` / `numpy 2.1.3`, GPU chứa `"T4"`.
2. Khối `tf32`: `cuda_matmul_allow_tf32 == false` và `cudnn_allow_tf32 == false`.
3. Khối `reproduction` (D034 cho mọi họ XLS-R): `passed == true`, mọi mẫu thỏa `|Δlogit| ≤ 0,05 + g` (với `g` là khoảng cách float32 liền kề), và `flips_outside_0_05_margin == 0`.
4. Kiểm tương đương phần cứng mới theo D033 mục 4 / D037 mục 3:
   - `|ΔEER| ≤ 0,02` điểm % so với EER dev tham chiếu (`0,816211%`).
   - Số mẫu đổi quyết định tại `decision_threshold` đã khóa `≤ 10`.
   - `|Δscore|` tối đa `≤ 0,05` theo đơn vị score đã lưu.

## 5. Phần mở rộng cho chấm `test-full` (sau khi mở cổng)

Khi kiểm dev đạt và người dùng xác nhận mở cổng (`test_gate_open=true`) + xác nhận riêng việc đưa `test-full` lên Kaggle:
1. **Dataset `test-full`:** đóng gói `data/processed/packed/closed_test_full_v1/{index.csv,metadata.json,waveforms.f32}` và `data/manifests/closed_test_full_v1.csv` (30.698 mẫu; kiểm SHA khớp `reports/pre_test_inventory.json`), tạo dataset private riêng sau khi người dùng duyệt upload.
2. **Dataset checkpoint 12 mô hình XLS-R:** dùng `scripts/build_kaggle_eval_bundle.py checkpoints` (không truyền `--with-reference` để tiết kiệm dung lượng) cho 12 mô hình trên GPU:
   - `X0` (3 seed): `original`
   - `X1` (3 seed): `original`, `roundtrip_40k`, `lowpass_7k`, `lowpass_4k`
   - `X1R` (3 seed, config `configs/test_evaluation_x1r.json`): `lowpass_7k`
   - `X1-scale2` (3 seed, config `configs/test_evaluation_scale2.json`): `original`
   Có thể tách thành 2–4 dataset checkpoint theo họ/cấu hình (mỗi checkpoint ~1,2 GB trừ X0 ~63 MB; tổng ~11,5 GB).
3. **Cấp phép test cục bộ:** chạy `scripts/evaluate_full_split.py --split test --write-permit ...` trên máy cục bộ cho từng nhóm mô hình × config tương ứng (tạo khóa trong `.cache/test_once*`, lưu `lock_sha256` vào permit), rồi đóng gói bằng `build_kaggle_eval_bundle.py permit`.
4. **Chia `assignments` 2 GPU & chia nhiều kernel nhỏ:** mỗi kernel dùng `assignments` hai GPU (`"0": [...]`, `"1": [...]`) để tận dụng cặp 2×T4 (`machine_shape: "NvidiaTeslaT4"`, tính quota theo giờ thực). Do hạn phiên Kaggle ~11 giờ (và 18 lượt chấm XLS-R hết khoảng 7–10 GPU-giờ, cộng 3 lượt X1 ×2), nên chia theo config/cặp mô hình (ví dụ: kernel 1 chạy `X0` 3 seed + `X1` seed 2026; kernel 2 chạy `X1` seed 2027/2028; kernel 3 chạy `X1R` 3 seed; kernel 4 chạy `X1-scale2` 3 seed) để mỗi kernel hoàn tất an toàn dưới trần phiên và nếu có sự cố kỹ thuật vẫn gom được phần đã xong (D037 mục 5).
