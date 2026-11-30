# Báo cáo DRIVE-02 — Bổ sung phần thiếu lên Google Drive

- Thời điểm lập báo cáo (UTC+7): 2026-11-24T15:45:41.352604+07:00
- Xác nhận của người dùng: `"Tải phần thiếu lên"` (24/11/2026).
- Dung lượng Drive (`rclone about gdrive: -v`): trống **4.867 TiB** (đã dùng 135.634 GiB / 5 TiB); không có cảnh báo `shared Google Drive client_id`.
- Tổng số file tải lên từ `.cache/drive02/files_from.txt`: **2,390** file (`44,642,837,976` byte ≈ **41.577 GiB**), dùng `rclone copy --immutable`.
- Quy mô dữ liệu liên quan: `train_development_scale2_v1` gồm **31,770** mẫu / **89** shard (`source_manifest`: `development_scale2_v1.csv`); `data/raw/vsasv_parquet/data/` gồm **35** shard mới + **68** shard đã có = **103** shard.
- Trạng thái cục bộ: **chưa xóa hoặc sửa bất kỳ file nguồn nào**; không chạy lệnh bị cấm (`sync/move/delete/purge/dedupe/cleanup/link`).

## Tổng hợp 4 nhóm đã tải lên `gdrive:DoAnTTNT_backup`

| Nhóm phạm vi | Số file mới tải | Tổng kích thước (byte) | GiB | Đã khớp trước đó | Khớp sau tải (`=`) | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| `checkpoints/b0_v2_scale2_seed{2026,2027,2028}` | 2,293 | 23,829,694,821 | 22.193 | 0 | 2,293 | seed2026: 429, seed2027: 1,003, seed2028: 861 |
| `data/processed/packed/train_development_scale2_v1` | 3 | 12,130,061,692 | 11.297 | 0 | 3 | `waveforms.f32`, `index.csv`, `metadata.json` (31,770 mẫu / 89 shard) |
| `data/raw/vsasv_parquet/data/` | 35 | 6,753,103,437 | 6.289 | 68 | 103 | 35 shard Parquet tải thêm cho scale2; 68 shard gốc đã có từ trước |
| `kaggle_outputs` (7 thư mục, trừ `checkpoint.pt`) | 59 | 1,929,978,026 | 1.797 | 8 | 67 | Report `.json`, `state.json`, `LATEST.json`, `.log`; 8 file report chính đã có từ DRIVE-01 |
| **Tổng cộng** | **2,390** | **44,642,837,976** | **41.577** | **76** | **2,466** | **0 dòng `+` / `*` / `!` còn lại trong phạm vi** |

### Các mục `+` đã loại trừ đúng phạm vi

| Lý do loại trừ | Số file | Kích thước (byte) |
|---|---:|---:|
| `excluded_kaggle_checkpoint_pt` | 12 | 15,074,724,036 |
| `forbidden_dir:.cache` | 4 | 337 |
| `forbidden_dir:.xlsr-offline-env` | 5,145 | 165,548,769 |
| `forbidden_dry_run` | 4,993 | 163,589,636 |
| `forbidden_incoming` | 68 | 149,172 |
| `forbidden_vsasv_parquet_cache` | 8 | 141,770 |

## Lệnh đã chạy, mã thoát và log

| Bước | Lệnh / phạm vi | Mã thoát | Kết quả chính | Log / bằng chứng |
|---|---|---:|---|---|
| Kiểm thử trước | `python -m unittest discover -s tests -v` | `0` | `571/571 OK (335.591s)` | `.cache/drive02/tests_before.log` |
| Bước 1 | `rclone about gdrive: -v` | `0` | Trống `4.867 TiB` (`135.634 GiB / 5 TiB`) | `.cache/drive02/about.txt` |
| Bước 2 | `rclone check {checkpoints,kaggle_outputs,data/processed,data/raw} ... --one-way --size-only` | `1, 1, 1, 1` | Lọc được `2.390` file trong phạm vi (`44.642.837.976` B) | `.cache/drive02/combined_*.txt`, `.cache/drive02/summary.json` |
| Bước 4 | `rclone copy . gdrive:DoAnTTNT_backup --files-from .cache/drive02/files_from.txt --immutable --dry-run` | `0` | `2.390/2.390` khớp, `0` thừa/thiếu/lỗi | `.cache/drive02/dryrun.log`, `.cache/drive02/dryrun_verify.json` |
| Bước 5–6 | `powershell -File .cache/drive02/run_upload.ps1` (người dùng chạy) | `0` | `41.017 GiB / 41.017 GiB, 100%, 9.053 MiB/s, ETA 0s; 2345 / 2345, 100%; Checks: 45 / 45, 100%, Listed 3922`, `2,388` sự kiện `Copied`, `1h35m54.4s`, `0` ERROR | `.cache/drive02/run_upload.ps1`, `.cache/drive02/copy.log` |
| Bước 7 | `rclone check . gdrive:DoAnTTNT_backup --files-from .cache/drive02/files_from.txt --one-way` | `0` | `0 differences found`, `2390` matching files (`1m52.3s`) | `.cache/drive02/check.log` |
| Bước 8 | `.venv\Scripts\python.exe .cache/drive02/verify_drive02_sha.py` | `0` | `9/9` file khớp SHA-256 trên `G:\My Drive\DoAnTTNT_backup` | `.cache/drive02/verify_sha.json` |
| Bước 9 | Chạy lại `rclone check --one-way --size-only` 4 thư mục + `verify_after_combined.py` | `0, 1, 0, 1` → `0` | `0` dòng `+`/`*`/`!` trong cả 4 nhóm phạm vi | `.cache/drive02/after_combined_*.txt`, `.cache/drive02/after_verify.json` |
| Kiểm thử sau | `python -m unittest discover -s tests -v` | `0` | `571/571 OK (577.690s)` | `.cache/drive02/tests_after.log` |

## Đối chiếu SHA-256 độc lập qua `G:\My Drive\DoAnTTNT_backup\`

| Vai trò | Đường dẫn tương đối | Kích thước (byte) | SHA-256 cục bộ & ổ `G:` (`hashlib`) | Khớp |
|---|---|---:|---|---|
| `packed_scale2_waveforms` | `data/processed/packed/train_development_scale2_v1/waveforms.f32` | 12,123,780,480 | `260d93d3762f20b564400d023d599d4151d8e74be618441aed255675f3e3da5e` | `True` |
| `packed_scale2_index` | `data/processed/packed/train_development_scale2_v1/index.csv` | 6,280,248 | `7eb18914d7d2ea3b101273d0ab4a4e882a0cac4c8676ae5c018a281086aa8080` | `True` |
| `packed_scale2_metadata` | `data/processed/packed/train_development_scale2_v1/metadata.json` | 964 | `3341f75b45f089c4b6b2f71ca3659233a87c6232d416a247b5886d7e0ecec48d` | `True` |
| `b0_scale2_seed2026_latest` | `checkpoints/b0_v2_scale2_seed2026/g-d9171f6b191147c088590d4a3e53df5c/checkpoint.pt` | 12,067,152 | `094236de12457d59e4d42d5497704870d993c2f13153970866b5c09129be5be5` | `True` |
| `b0_scale2_seed2026_best` | `checkpoints/b0_v2_scale2_seed2026/g-560f868fb9a64b5f8bfa5aa3be05a24f/checkpoint.pt` | 11,741,840 | `2625b90eef4751ec25abab10e9d21d4f450b92faa0accf08bf65d1b8ac644b4e` | `True` |
| `b0_scale2_seed2027_latest` | `checkpoints/b0_v2_scale2_seed2027/g-10daf562e3214840994f9c915ce292f3/checkpoint.pt` | 12,717,776 | `4f0b70ffd11d02b202d1336745cb084e997e9caa4b05773dc5d9b9577370be3a` | `True` |
| `b0_scale2_seed2027_best` | `checkpoints/b0_v2_scale2_seed2027/g-a8cbe336fff1462aa9b223a66ad11612/checkpoint.pt` | 12,392,464 | `0fad2b746eb969cf11452e4b86deabbdb20820620abc0d2559c6ca7c849dc57b` | `True` |
| `b0_scale2_seed2028_latest` | `checkpoints/b0_v2_scale2_seed2028/g-40c39180d5a24c7d984b38f928d91c64/checkpoint.pt` | 12,555,152 | `7f95c551ba650ed5fb554d528f326e2c08aa16352e2e4fac26a865b18f56fe25` | `True` |
| `b0_scale2_seed2028_best` | `checkpoints/b0_v2_scale2_seed2028/g-bce5768ff7e2440182c7bba62c02a7f4/checkpoint.pt` | 12,229,840 | `45b89b187fc97dcfef979e00b439d9988611be46cfd690ac6a6c3e4d410ba67e` | `True` |
