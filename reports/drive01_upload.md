# Báo cáo DRIVE-01 — Đưa checkpoint XLS-R, manifest và source lên Drive; kiểm hash dev-full / test-full

- Thời điểm (UTC+7): 2026-11-24T01:43:24.518206+07:00
- Commit nguồn: `47352d11f5300e544ec07bb5b95730fc41e54c3f` (`core.autocrlf=false` cho zip/snapshot để giữ nguyên SHA các file LF).
- Dung lượng Drive (`rclone about gdrive: -v`): trống **4.875 TiB** (đã dùng 127.113 GiB / 5 TiB).
- Tổng số file bổ sung từ danh sách thiếu: **18** file (`8,469,504,074` byte ≈ `7,888 GiB`), `--immutable` không ghi đè/xóa; giữ nguyên **8** file XLS-R đã có trên Drive (X0 seed 2026 và X1 ×1 2026/2027/2028) → đủ cả **12** mục XLS-R trên 3 registry chính thức (`3 X0 + 3 X1 + 3 X1R + 3 X1-scale2`).
- Source snapshot: `gdrive:DoAnTTNT_backup/_local_only/2026-11-24/source_47352d1` (**619** file, `214,158 MiB`; `source_47352d1.zip` SHA-256 `c2594dddb29374387b3a1f89e08bffcc802a0398442f502c406e61a3e90b4b94`; `colab/xlsr_colab_entry.py` SHA-256 `d287ad481068f26d750fb8768ec350575d1546df6ee7dc16c3b2aedfa03bb49d`).
- Băm byte thuần cho test-full, không đọc nội dung hay nhãn; `0` khóa trong `.cache/test_once*`; không file theo dõi nào bị sửa.

## Danh sách 18 file đã thêm vào `gdrive:DoAnTTNT_backup`

| Vai trò | Mục | Đường dẫn tương đối | Kích thước (byte) | SHA-256 cục bộ |
|---|---|---|---:|---|
| checkpoint | X0-seed2027 | `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2027/g-b5f83eeebb6e495687bbfc18582ccb2e/checkpoint.pt` | 62794093 | `8abb0823ec9a6742c8b0359aaa9f65b0cf705609fab28623d54ed53575592693` |
| source_report | X0-seed2027 | `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/reports/xlsr_X0_seed2027.json` | 124698740 | `ae4dd9a1add9a99b4a89502f238ff710cf00ab37fef878be84f354bb0059c61e` |
| checkpoint | X0-seed2028 | `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2028/g-566455e72f93402e85f17b3c3dfe935e/checkpoint.pt` | 62794157 | `e25fc2203b40b84e92d973d5718bad892214b1cba286c0a95e97f036f6692e59` |
| source_report | X0-seed2028 | `kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/reports/xlsr_X0_seed2028.json` | 124718574 | `79592f9224e27d5850243bfca69b2dcc154d027873163aa1ebf380ab2c2058b0` |
| checkpoint | X1-L8-lr3e-5-lp7k-seed2026 | `kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2026/g-98c5c2e9fc9e4f3cad966e8c6147add8/checkpoint.pt` | 1261368667 | `1eba926cc391fac92f9a2fad7be83b80888a5d6e1df08a785a3c5f18417419b9` |
| source_report | X1-L8-lr3e-5-lp7k-seed2026 | `kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/reports/xlsr_X1-L8-lr3e-5-lp7k_seed2026.json` | 124371974 | `8ac5358945bc4cfecee1232200739ebba05c9111a7e4c66e4a286895868238de` |
| checkpoint | X1-L8-lr3e-5-lp7k-seed2027 | `kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2027/g-a543c4754fcb45b487282d145e318f0a/checkpoint.pt` | 1250548955 | `a33ac5df303824fface3012edbb7355a40303e241454cda96b1acbd7ee5ce56e` |
| source_report | X1-L8-lr3e-5-lp7k-seed2027 | `kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/reports/xlsr_X1-L8-lr3e-5-lp7k_seed2027.json` | 101163970 | `774232a2a35a025abed6d054d1664a3bab77c9b1217070e6b7dd9902dc086347` |
| checkpoint | X1-L8-lr3e-5-lp7k-seed2028 | `kaggle_outputs/xlsr-d028-X1R-seed2028-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2028/g-cf5a69e95e384ee6b3352668aa948e70/checkpoint.pt` | 1250548955 | `0fb9a9f76a8a149baf196ebf8edeeb80a8e2e984610a7a495ddc4fdeeb0dc884` |
| source_report | X1-L8-lr3e-5-lp7k-seed2028 | `kaggle_outputs/xlsr-d028-X1R-seed2028-v1/reports/xlsr_X1-L8-lr3e-5-lp7k_seed2028.json` | 102381358 | `228ca34933d75cfd8d3e99e63f3eb2fe1dbe0d11da57f4234b95c389d58be6b3` |
| checkpoint | scale2-X1-L8-lr3e-5-seed2026 | `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2026/g-77f65dc59bdd4c87b939552eada88692/checkpoint.pt` | 1250983067 | `36e4cb21dee17bb55770409a6c78d07ac9c057eeeaf4f7762d3624d05e8b9905` |
| source_report | scale2-X1-L8-lr3e-5-seed2026 | `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/reports/xlsr_scale2_X1-L8-lr3e-5_seed2026.json` | 100829503 | `0e6cfe5995155273eea6c6644f78bce830baac2afaa6b41d044fde1fcf2f732c` |
| checkpoint | scale2-X1-L8-lr3e-5-seed2027 | `kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2027/g-2f64908aa31b4ea09320fa58bfec0277/checkpoint.pt` | 1250983067 | `a9ed12b3cdb3805f46836cb2a371e07014fdab835704eacf6956edecb31c4e6f` |
| source_report | scale2-X1-L8-lr3e-5-seed2027 | `kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/reports/xlsr_scale2_X1-L8-lr3e-5_seed2027.json` | 103729211 | `06fc6971a330d5f11c530cfd21e8d34e002446e136bec67b962f6e9be259f60d` |
| checkpoint | scale2-X1-L8-lr3e-5-seed2028 | `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2028/g-f38317599c1b49aa8a10acbab9723572/checkpoint.pt` | 1229085531 | `195a8c7be547b2eff3994d363de9edddfcb485f0c55cbbc2a9e2a58e68d9c235` |
| source_report | scale2-X1-L8-lr3e-5-seed2028 | `kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/reports/xlsr_scale2_X1-L8-lr3e-5_seed2028.json` | 58116522 | `c6e8604320874c461422c54d4a0d9b1d380cfa4e4ff1704b4a882b5d23687897` |
| manifest_dev | - | `data/manifests/closed_dev_full_v1.csv` | 5849209 | `a79f1bb2595bc46b08ce30b8652234b1858cc26e558e2ccd33632435df1a5360` |
| manifest_test | - | `data/manifests/closed_test_full_v1.csv` | 4538521 | `0a7a70bc8ededdd83e5f6df06580fc954c6f2da848366e37bc265331ca17d266` |

## Kết quả kiểm tra (`rclone check` & SHA-256 qua ổ `G:`)

| Kiểm tra | Lệnh / phạm vi | Kết quả | Log |
|---|---|---|---|
| Upload bổ sung (18 file) | `rclone check . gdrive:DoAnTTNT_backup --files-from .cache/drive01/files_from.txt --one-way` | exit `0`, `0 differences found`, `18 matching files` | `.cache/drive01/check_uploaded.log` |
| Source snapshot (`47352d1` + `colab/`) | `rclone check .cache/drive01/source_47352d1 .../_local_only/2026-11-24/source_47352d1 --one-way` | exit `0`, `0 differences found`, `619 matching files` | `.cache/drive01/check_source.log` |
| `closed_test_full_v1` (2 chiều) | `rclone check data/processed/packed/closed_test_full_v1 gdrive:.../closed_test_full_v1` | exit `0`, `0 differences found`, `3 matching files` | `.cache/drive01/check_test_full.log` |
| `closed_dev_full_v1` (2 chiều) | `rclone check data/processed/packed/closed_dev_full_v1 gdrive:.../closed_dev_full_v1` | exit `0`, `0 differences found`, `3 matching files` | `.cache/drive01/check_dev_full.log` |
| SHA-256 qua `G:\My Drive\DoAnTTNT_backup\` | `verify_drive_sha.py` (`test index.csv`, `test metadata.json`, `closed_test_full_v1.csv`, `closed_dev_full_v1.csv`) | exit `0`, `4/4 matched=True` | `.cache/drive01/verify_drive_sha.json` |

## Đường dẫn Drive dùng cho PREGATE-02 và chấm test Colab

| Tham số / thành phần Colab | Đường dẫn trên Colab sau `drive.mount('/content/drive')` | Ghi chú sử dụng |
|---|---|---|
| Source snapshot (Ô 2) | `/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-24/source_47352d1` | Chép sang `/content/src_tree` (gồm `scripts/`, `src/`, `configs/`, `reports/model_registry_*.json`, `colab/xlsr_colab_entry.py`) |
| Trọng số XLSR (Ô 4) | `/content/drive/MyDrive/DoAnTTNT_backup/data/raw/xlsr/wav2vec2-xls-r-300m` | Chép vào `/content/data/wav2vec2-xls-r-300m` |
| `dev` manifest & packed (PREGATE-02) | `/content/drive/MyDrive/DoAnTTNT_backup/data/manifests/closed_dev_full_v1.csv` & `.../data/processed/packed/closed_dev_full_v1` | Chép vào `/content/data/` (`--data-root /content/data`) |
| `test` manifest & packed (chấm test) | `/content/drive/MyDrive/DoAnTTNT_backup/data/manifests/closed_test_full_v1.csv` & `.../data/processed/packed/closed_test_full_v1` | Chỉ dùng sau khi mở cổng và có cấp phép test; chép vào `/content/data/` |
| `--checkpoint-root` nguồn | `/content/drive/MyDrive/DoAnTTNT_backup` | Chép từng `<checkpoint>` tương đối trong registry sang `/content/ckpt/<checkpoint>` |
| `--reference-root` nguồn (dev) | `/content/drive/MyDrive/DoAnTTNT_backup` | Chép từng `<source_report>` cần kiểm tái tạo dev (hoặc trỏ Drive đã mount ở PREGATE-02) |
