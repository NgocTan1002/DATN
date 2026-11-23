# Báo cáo chuẩn bị REG-S2-02 — Evaluator & Registry chính thức scale2 (D036)

- Thời điểm (UTC+7): 2026-11-23T22:07:05.774162+07:00
- Trạng thái: hoàn tất thực thi và sửa assert sau khi điền SHA, chờ Claude kiểm độc lập.
- Kiểm thử: **560/560** đạt sau khi điền `registry_sha256` (tăng từ 553 lên 560; +7 test trong `tests/test_evaluate_scale2.py`; log `.cache/reg_s2_02_fix/suite.log`).
- Sai lệch đã sửa (REG-S2-02-FIX): assert `self.assertIsNone(self.config["registry_sha256"])` viết từ REG-S2-01 trong `tests/test_registry_scale2.py` bị lỗi thời sau bước 8 điền SHA (phát hiện khi Claude chạy lại suite được 559/560); đã thay bằng kiểm tra chuỗi hex 64 ký tự khớp SHA-256 file `reports/model_registry_scale2.json`.

## Tóm tắt thay đổi mã

- `scripts/evaluate_full_split.py`: thêm `base_family()` (`B0-v2-scale2 -> B0-v2`, `X1-scale2 -> X1`) và `_allowed_families(decision)`; hỗ trợ `D036` trong `authorize_test` (đòi cả cổng `D032` và `pre_test_checks`), `Models`, `choose_indices`, `reproduction` (B0 theo xác suất `<= 1e-5`, X1 theo logit `<= 0,05`), `run` (`seed_summaries`), `check_device` (cấm CUDA với B0 scale2), `write_permit` (điều kiện mặc định `["original"]`) và `main`.
- `tests/test_registry_scale2.py`: cập nhật `test_real_scale2_config_valid_and_gate_closed` để kiểm `registry_sha256` là hex 64 ký tự và khớp `reports/model_registry_scale2.json` (thay cho `assertIsNone`).
- `docs/guides/colab_test_scoring.md`: bổ sung hướng dẫn chấm mô hình scale2 (B0 trên CPU, X1 trên Colab L4, khóa `.cache/test_once_scale2`).

## Kiểm tái tạo dev trên CPU (200 mẫu × 6 mô hình)

Nguồn: `reports/eval_dev_scale2_check.json` (`use_test=false`, `device=cpu`, `split=dev`).

| model_id | samples | selection | max diff | flips | passed |
|---|---:|---|---:|---:|---|
| scale2-B0-v2-seed2026 | 200 | first_manifest_rows | prob 0.000e+00 | 0 | True |
| scale2-B0-v2-seed2027 | 200 | first_manifest_rows | prob 0.000e+00 | 0 | True |
| scale2-B0-v2-seed2028 | 200 | first_manifest_rows | prob 0.000e+00 | 0 | True |
| scale2-X1-L8-lr3e-5-seed2026 | 200 | first_rows_of_T19b_subset | logit 0.000075 | 0 | True |
| scale2-X1-L8-lr3e-5-seed2027 | 200 | first_rows_of_T19b_subset | logit 0.000103 | 0 | True |
| scale2-X1-L8-lr3e-5-seed2028 | 200 | first_rows_of_T19b_subset | logit 0.000052 | 0 | True |

## Đóng băng registry chính thức scale2 (D036 / D037 mục 6)

- `reports/model_registry_scale2.json` (`role=official`, `entries=6`, `complete=True`): SHA-256 `28aa486e51c72e8c74aff88d77d5db2b438ca87ece77c0aa35a5bab0aab06788`
- `reports/model_registry_scale2_draft.json` (nguồn, không đổi): SHA-256 `60bfe3db71df245e242708a704e4903f0341aa39080badf221d4cd107031e316`
- `configs/test_evaluation_scale2.json` (đã điền `registry_sha256`, `test_gate_open=false`): SHA-256 `291293702852d6cc8b618bf74440496f4b5ab0388018177de6f8387c0fc3dee0`
- `protocol_sha256` (không đổi trước/sau điền SHA): `9d1b128ec21aba770b3ab96243ca589a850aeb7ffeb506b7895aeba824f840f6`

## Kiểm đường cấp phép D036 trên dev (50 mẫu CPU)

- Chạy `--permit .cache/reg_s2_02/permit_dev.json --limit 50 --device cpu` cho `scale2-X1-L8-lr3e-5-seed2026` và `scale2-B0-v2-seed2026`: cả hai `complete=true`, `reproduction.passed=true`, score & logit trùng 50/50 (`max_diff=0.0`) với `reports/eval_dev_scale2_check.json`.
- Chạy lại cùng lệnh: bỏ qua `2/2` (`completed=[]`).
- Sửa 1 ký tự `registry_sha256` trong bản sao cấp phép: từ chối với mã thoát `1` trước khi mở dữ liệu (`permit_sha256 không khớp nội dung cấp phép`).
- Xác nhận `0` file trong `.cache/test_once*`; các config/registry v1, X1R và bản nháp scale2 không đổi byte.

## Trạng thái D037 mục 6

- Điều kiện 1 (ba registry chính thức `v1`, `X1R`, `scale2` đã đóng băng và điền SHA-256 vào config): hoàn tất kỹ thuật (scale2 chờ Claude kiểm REG-S2-02).
- Điều kiện 2 (`t22_claude_verified` và `test_dataset_inventory_checked` = `true` trong `configs/test_evaluation.json`): đạt từ PREGATE-01.
- Việc còn lại trước cổng: Claude kiểm REG-S2-02 → đưa `test-full` lên Drive (cần người dùng xác nhận riêng) → `PREGATE-02` (thử Colab L4 trên dev-full) → người dùng tự mở cổng.
