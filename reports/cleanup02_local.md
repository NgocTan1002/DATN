# Báo cáo CLEANUP-02 — Dọn bản cục bộ đã có bản sao kiểm chứng trên Drive

- Thời điểm lập báo cáo (UTC+7): 2026-11-24T19:32:06.574785+07:00
- Xác nhận của người dùng: `"tôi duyệt xóa các nhóm đấy"` (24/11/2026); kiểm Điểm dừng 1 bởi Claude đạt trước khi xóa.
- Cổng test: `test_gate_open=false`. Toàn bộ file do 3 registry đóng băng (`v1`, `X1R`, `scale2`) tham chiếu cùng `state.json`/`LATEST.json` được **giữ nguyên cục bộ** tới khi chấm test xong.
- Tổng đã xóa: **3,588** file (`60,006,650,047` byte ≈ **55.886 GiB**) và **1,759** thư mục con rỗng dưới 3 nhóm (không xóa thư mục gốc nhóm).
- Dung lượng trống ổ `C:\`: trước nhiệm vụ (`before.json`) `28,450,250,752` B (26.496 GiB) | ngay trước xóa `23,377,526,784` B (21.772 GiB) | sau xóa `83,386,781,696` B (77.660 GiB).
- Dung lượng ổ `C:\` thu hồi đo được: **+60,009,254,912 B** (**+55.888 GiB**) so với ngay trước xóa (và **+54,936,530,944 B** / **+51.164 GiB** so với `before.json`, phần chênh ~4,7 GiB phát sinh do cache DriveFS khi đọc 23,9 GB kiểm SHA qua `G:`).
- Không xóa hoặc sửa gì trên `gdrive:DoAnTTNT_backup`, `C:/Users/Admin/Documents/DoAnTTNT-xlsr`, `data/metadata/`, `data/splits/`, `configs/audio.json`.

## Tổng hợp theo 3 nhóm

| Nhóm | Trước xóa (file / byte) | Đã xóa (file / byte / GiB) | Còn lại (file / byte) | Ghi chú giữ lại |
|---|---:|---:|---:|---|
| **A** (`checkpoints/b0_v2_*`) | 3,404 / 34,633,676,504 | 3,386 / 34,493,733,966 (32.125 GiB) | 18 / 139,942,538 | 18 file `keep_set` (`checkpoint.pt`, `state.json`, `LATEST.json` của 6 model B0) |
| **B** (`train_development_scale2_v1`) | 3 / 12,130,061,692 | 3 / 12,130,061,692 (11.297 GiB) | 0 / 0 | Đã lên Drive đủ ở DRIVE-02 (`31.770` mẫu / `89` shard); giữ nguyên `closed_dev/test_full_v1` & `20k_v2` |
| **C** (`kaggle_outputs/`) | 10,397 / 42,393,151,633 | 199 / 13,382,854,389 (12.464 GiB) | 10,198 / 29,010,297,244 | 48 file `keep_set` + 10,150 file chưa có trên Drive (gồm 12 `checkpoint.pt` trung gian, `.xlsr-offline-env`, `dry-run`) |
| **Tổng cộng** | **13,804 / 89,156,889,829** | **3,588 / 60,006,650,047 (55.886 GiB)** | **10,216 / 29,150,239,782** | 66/66 `keep_set` + 6/6 `reports/b0_v2_*.json` còn nguyên |

## Lệnh đã chạy, mã thoát và log

| Giai đoạn | Lệnh / Script | Mã thoát | Kết quả chính | Log / Bằng chứng |
|---|---|---:|---|---|
| Bước 1 | `.venv\Scripts\python.exe .cache/cleanup02/record_before.py` | `0` | 0 tiến trình ghi nhóm; ổ C trống `28,450,250,752` B | `.cache/cleanup02/before.txt`, `before.json` |
| Bước 2 (trước) | `unittest` / `check_leakage.py` / `smoke_test_dataset_loader.py` | `0, 0, 0` | `571/571 OK (221.851s)`; `ĐẠT:`; `Dataset loader amplitude-policy smoke test: ĐẠT` | `.cache/cleanup02/{unittest,leakage,smoke}_before.log` |
| Bước 3–4 | `build_cleanup_lists.py` & `rclone check` (`keep_set`) | `0, 0` | `keep_set`: `66` file; `0 differences found` (`66`, `19.0s`) | `.cache/cleanup02/keep_set.txt`, `delete_list.txt`, `delete_summary.json`, `check_keep_set.log` |
| Bước 5 | `rclone check` (`delete_list`) & `verify_sha_over_100mb.py` | `0, 0` | `0 differences found` (`3588`, `2m55.4s`); `21/21` file `> 100 MB` (`23,908,189,458` B) khớp SHA trên `G:` | `.cache/cleanup02/check_before_delete.log`, `sha_verify.json` |
| Bước 7–8 | `.venv\Scripts\python.exe .cache/cleanup02/execute_cleanup.py` | `0` | Xóa `3,588` file (`60,006,650,047` B) + `1,759` thư mục rỗng; `66/66` `keep_set` nguyên vẹn | `.cache/cleanup02/deleted.jsonl`, `removed_empty_dirs.txt`, `after.txt`, `after.json` |
| Bước 9 (sau) | `unittest` / `check_leakage.py` / `smoke_test_dataset_loader.py` | `0, 0, 0` | `571/571 OK (380.499s)`; `ĐẠT:`; `Dataset loader amplitude-policy smoke test: ĐẠT` | `.cache/cleanup02/{unittest,leakage,smoke}_after.log` |
| Bước 9 (Drive→máy) | `rclone check gdrive:DoAnTTNT_backup . --files-from .cache/cleanup02/keep_set.txt --one-way` | `0` | `0 differences found`, `66` matching files (`19.8s`) | `.cache/cleanup02/check_keep_set_after.log` |

## Danh sách giữ lại bắt buộc (`keep_set` và report registry)

Lý do giữ lại: mọi file do 3 registry đóng băng (`reports/model_registry_v1.json`, `reports/model_registry_x1r.json`, `reports/model_registry_scale2.json`) tham chiếu (`checkpoint`, `source_report`, chuẩn hóa bằng `registry_relpath`) cùng toàn bộ file trong thư mục generation (`state.json`) và `LATEST.json` phải giữ nguyên tới khi mở cổng và chấm test xong (D032, D035, D036, D037).

### 1. Trong 3 nhóm xóa (`keep_set.txt` — 66 file, đã xác nhận 66/66 nguyên vẹn & khớp Drive)

| Đường dẫn | Kích thước (byte) |
|---|---:|
| `checkpoints/b0_v2_scale2_seed2026/LATEST.json` | 551 |
| `checkpoints/b0_v2_scale2_seed2026/g-560f868fb9a64b5f8bfa5aa3be05a24f/checkpoint.pt` | 11,741,840 |
| `checkpoints/b0_v2_scale2_seed2026/g-560f868fb9a64b5f8bfa5aa3be05a24f/state.json` | 10,600,588 |
| `checkpoints/b0_v2_scale2_seed2027/LATEST.json` | 551 |
| `checkpoints/b0_v2_scale2_seed2027/g-a8cbe336fff1462aa9b223a66ad11612/checkpoint.pt` | 12,392,464 |
| `checkpoints/b0_v2_scale2_seed2027/g-a8cbe336fff1462aa9b223a66ad11612/state.json` | 12,649,591 |
| `checkpoints/b0_v2_scale2_seed2028/LATEST.json` | 551 |
| `checkpoints/b0_v2_scale2_seed2028/g-bce5768ff7e2440182c7bba62c02a7f4/checkpoint.pt` | 12,229,840 |
| `checkpoints/b0_v2_scale2_seed2028/g-bce5768ff7e2440182c7bba62c02a7f4/state.json` | 12,220,143 |
| `checkpoints/b0_v2_seed2026/LATEST.json` | 551 |
| `checkpoints/b0_v2_seed2026/g-951dc37b31054c3ab33a74816a20423c/checkpoint.pt` | 11,763,280 |
| `checkpoints/b0_v2_seed2026/g-951dc37b31054c3ab33a74816a20423c/state.json` | 10,974,110 |
| `checkpoints/b0_v2_seed2027/LATEST.json` | 551 |
| `checkpoints/b0_v2_seed2027/g-1f9266acc9704954850fdafaa2be1b61/checkpoint.pt` | 11,763,280 |
| `checkpoints/b0_v2_seed2027/g-1f9266acc9704954850fdafaa2be1b61/state.json` | 10,927,369 |
| `checkpoints/b0_v2_seed2028/LATEST.json` | 551 |
| `checkpoints/b0_v2_seed2028/g-86bc3dc8b0cd4dbf91b4f84e4bc62c4b/checkpoint.pt` | 11,763,344 |
| `checkpoints/b0_v2_seed2028/g-86bc3dc8b0cd4dbf91b4f84e4bc62c4b/state.json` | 10,913,383 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2027/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2027/g-b5f83eeebb6e495687bbfc18582ccb2e/checkpoint.pt` | 62,794,093 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2027/g-b5f83eeebb6e495687bbfc18582ccb2e/state.json` | 115,928,592 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2028/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2028/g-566455e72f93402e85f17b3c3dfe935e/checkpoint.pt` | 62,794,157 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2028/g-566455e72f93402e85f17b3c3dfe935e/state.json` | 115,948,421 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/reports/xlsr_X0_seed2027.json` | 124,698,740 |
| `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/reports/xlsr_X0_seed2028.json` | 124,718,574 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f/checkpoint.pt` | 1,228,907,803 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f/state.json` | 31,061,846 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/reports/xlsr_X1-L8-lr3e-5_seed2026.json` | 56,565,892 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2027-resume1/checkpoints/xlsr_X1-L8-lr3e-5_seed2027/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2027-resume1/checkpoints/xlsr_X1-L8-lr3e-5_seed2027/g-282249872e1b414a9d94f0b1803cdff3/checkpoint.pt` | 1,261,367,003 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2027-resume1/checkpoints/xlsr_X1-L8-lr3e-5_seed2027/g-282249872e1b414a9d94f0b1803cdff3/state.json` | 92,837,302 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2027-resume1/reports/xlsr_X1-L8-lr3e-5_seed2027.json` | 121,626,305 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2028/checkpoints/xlsr_X1-L8-lr3e-5_seed2028/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2028/checkpoints/xlsr_X1-L8-lr3e-5_seed2028/g-f2b46a53c64546cda26fb9156cabc0bf/checkpoint.pt` | 1,245,137,435 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2028/checkpoints/xlsr_X1-L8-lr3e-5_seed2028/g-f2b46a53c64546cda26fb9156cabc0bf/state.json` | 63,104,541 |
| `kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2028/reports/xlsr_X1-L8-lr3e-5_seed2028.json` | 90,369,876 |
| `kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2027/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2027/g-a543c4754fcb45b487282d145e318f0a/checkpoint.pt` | 1,250,548,955 |
| `kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2027/g-a543c4754fcb45b487282d145e318f0a/state.json` | 73,490,118 |
| `kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/reports/xlsr_X1-L8-lr3e-5-lp7k_seed2027.json` | 101,163,970 |
| `kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2026/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2026/g-98c5c2e9fc9e4f3cad966e8c6147add8/checkpoint.pt` | 1,261,368,667 |
| `kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2026/g-98c5c2e9fc9e4f3cad966e8c6147add8/state.json` | 94,457,310 |
| `kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/reports/xlsr_X1-L8-lr3e-5-lp7k_seed2026.json` | 124,371,974 |
| `kaggle_outputs/xlsr-d028-X1R-seed2028-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2028/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-X1R-seed2028-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2028/g-cf5a69e95e384ee6b3352668aa948e70/checkpoint.pt` | 1,250,548,955 |
| `kaggle_outputs/xlsr-d028-X1R-seed2028-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2028/g-cf5a69e95e384ee6b3352668aa948e70/state.json` | 73,722,114 |
| `kaggle_outputs/xlsr-d028-X1R-seed2028-v1/reports/xlsr_X1-L8-lr3e-5-lp7k_seed2028.json` | 102,381,358 |
| `kaggle_outputs/xlsr-d028-x0-seed2026-s1/checkpoints/xlsr_X0_seed2026/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d028-x0-seed2026-s1/checkpoints/xlsr_X0_seed2026/g-abed3ebec5414723ba47db431882f748/checkpoint.pt` | 62,793,325 |
| `kaggle_outputs/xlsr-d028-x0-seed2026-s1/checkpoints/xlsr_X0_seed2026/g-abed3ebec5414723ba47db431882f748/state.json` | 115,907,573 |
| `kaggle_outputs/xlsr-d028-x0-seed2026-s1/reports/xlsr_X0_seed2026.json` | 124,676,964 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2026/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2026/g-77f65dc59bdd4c87b939552eada88692/checkpoint.pt` | 1,250,983,067 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2026/g-77f65dc59bdd4c87b939552eada88692/state.json` | 72,573,178 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2028/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2028/g-f38317599c1b49aa8a10acbab9723572/checkpoint.pt` | 1,229,085,531 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2028/g-f38317599c1b49aa8a10acbab9723572/state.json` | 31,582,857 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/reports/xlsr_scale2_X1-L8-lr3e-5_seed2026.json` | 100,829,503 |
| `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/reports/xlsr_scale2_X1-L8-lr3e-5_seed2028.json` | 58,116,522 |
| `kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2027/LATEST.json` | 538 |
| `kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2027/g-2f64908aa31b4ea09320fa58bfec0277/checkpoint.pt` | 1,250,983,067 |
| `kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2027/g-2f64908aa31b4ea09320fa58bfec0277/state.json` | 75,253,548 |
| `kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/reports/xlsr_scale2_X1-L8-lr3e-5_seed2027.json` | 103,729,211 |

### 2. Ngoài 3 nhóm xóa (`reports/` — 6 file, giữ nguyên trong `reports/` tới khi chấm test xong)

| Đường dẫn | Kích thước (byte) |
|---|---:|
| `reports/b0_v2_ext_seed2026.json` | 12,505,833 |
| `reports/b0_v2_ext_seed2027.json` | 12,458,802 |
| `reports/b0_v2_ext_seed2028.json` | 12,444,863 |
| `reports/b0_v2_scale2_seed2026.json` | 12,759,451 |
| `reports/b0_v2_scale2_seed2027.json` | 15,159,621 |
| `reports/b0_v2_scale2_seed2028.json` | 14,643,970 |

## Lệnh khôi phục từ Google Drive (khi cần)

Chạy từ gốc repository `C:\Users\Admin\Documents\DoAnTTNT` theo `docs/guides/drive_backup.md` (không chạy trong phiên cleanup này):

```powershell
# Nhóm A: checkpoints B0 v2 (x1 và scale2)
rclone copy gdrive:DoAnTTNT_backup/checkpoints/b0_v2_seed2026 checkpoints/b0_v2_seed2026 -P
rclone check gdrive:DoAnTTNT_backup/checkpoints/b0_v2_seed2026 checkpoints/b0_v2_seed2026 --one-way

rclone copy gdrive:DoAnTTNT_backup/checkpoints/b0_v2_seed2027 checkpoints/b0_v2_seed2027 -P
rclone check gdrive:DoAnTTNT_backup/checkpoints/b0_v2_seed2027 checkpoints/b0_v2_seed2027 --one-way

rclone copy gdrive:DoAnTTNT_backup/checkpoints/b0_v2_seed2028 checkpoints/b0_v2_seed2028 -P
rclone check gdrive:DoAnTTNT_backup/checkpoints/b0_v2_seed2028 checkpoints/b0_v2_seed2028 --one-way

rclone copy gdrive:DoAnTTNT_backup/checkpoints/b0_v2_scale2_seed2026 checkpoints/b0_v2_scale2_seed2026 -P
rclone check gdrive:DoAnTTNT_backup/checkpoints/b0_v2_scale2_seed2026 checkpoints/b0_v2_scale2_seed2026 --one-way

rclone copy gdrive:DoAnTTNT_backup/checkpoints/b0_v2_scale2_seed2027 checkpoints/b0_v2_scale2_seed2027 -P
rclone check gdrive:DoAnTTNT_backup/checkpoints/b0_v2_scale2_seed2027 checkpoints/b0_v2_scale2_seed2027 --one-way

rclone copy gdrive:DoAnTTNT_backup/checkpoints/b0_v2_scale2_seed2028 checkpoints/b0_v2_scale2_seed2028 -P
rclone check gdrive:DoAnTTNT_backup/checkpoints/b0_v2_scale2_seed2028 checkpoints/b0_v2_scale2_seed2028 --one-way

# Nhóm B: packed train scale2
rclone copy gdrive:DoAnTTNT_backup/data/processed/packed/train_development_scale2_v1 data/processed/packed/train_development_scale2_v1 -P
rclone check gdrive:DoAnTTNT_backup/data/processed/packed/train_development_scale2_v1 data/processed/packed/train_development_scale2_v1 --one-way

# Nhóm C: kaggle_outputs (chỉ phần đã sao lưu trên Drive)
rclone copy gdrive:DoAnTTNT_backup/kaggle_outputs kaggle_outputs -P
rclone check gdrive:DoAnTTNT_backup/kaggle_outputs kaggle_outputs --one-way
```
