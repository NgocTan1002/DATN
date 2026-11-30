# Báo cáo GATE-01 — Mở cổng test, cấp phép và sao lưu khóa một lần

- **Thời điểm mở cổng (UTC+7):** `2026-11-30T12:09:11.421237+07:00` (`2026-11-30T05:09:11.421237+00:00`)
- **Commit nền:** `6b6f7ea63a6ee63dee4bfbfac9c98875c49591eb`
- **Xác nhận người dùng:** `"Tôi mở cổng test"` (30/11/2026); `"Duyệt ghi chú"` (30/11/2026).
- **Trạng thái chấm điểm:** **chưa chấm bất kỳ mô hình nào**; không đọc nội dung, nhãn hay audio tập `test-full`.

## 1. Mở cổng 3 file cấu hình (`test_gate_open: false -> true`)

| Config | Quyết định | Trước | Sau | `protocol_sha256` (không đổi) | `registry_sha256` (khớp registry) |
|---|---|---|---|---|---|
| `configs/test_evaluation.json` | `D032` | `False` | `True` | `30a21493d1c9ae130152c2927ced29a8644922317c93bd234d9b04189480e94c` | `4a4feef965b9ca50d8b609b9f9bdea7561dfc821427972cd0fd4320ef23a3c5c` |
| `configs/test_evaluation_x1r.json` | `D035` | `False` | `True` | `8e0deeefcf6e3a6827ff583145102f56c0083349041b564cdcdc841ba111584a` | `d5e404ef6eaec0aa67324c6d4838455aefb9e5dfb9aee4bbbc7ff93bb3bd8d09` |
| `configs/test_evaluation_scale2.json` | `D036` | `False` | `True` | `9d1b128ec21aba770b3ab96243ca589a850aeb7ffeb506b7895aeba824f840f6` | `28aa486e51c72e8c74aff88d77d5db2b438ca87ece77c0aa35a5bab0aab06788` |

```diff
diff --git a/configs/test_evaluation.json b/configs/test_evaluation.json
index d58a640..328e7af 100644
--- a/configs/test_evaluation.json
+++ b/configs/test_evaluation.json
@@ -1,7 +1,7 @@
 {
   "schema_version": 1,
   "decision": "D032",
-  "test_gate_open": false,
+  "test_gate_open": true,
   "registry_path": "reports/model_registry_v1.json",
   "registry_sha256": "4a4feef965b9ca50d8b609b9f9bdea7561dfc821427972cd0fd4320ef23a3c5c",
   "required_models": [
diff --git a/configs/test_evaluation_scale2.json b/configs/test_evaluation_scale2.json
index 1ac557f..3fa739b 100644
--- a/configs/test_evaluation_scale2.json
+++ b/configs/test_evaluation_scale2.json
@@ -1,7 +1,7 @@
 {
   "schema_version": 1,
   "decision": "D036",
-  "test_gate_open": false,
+  "test_gate_open": true,
   "registry_path": "reports/model_registry_scale2.json",
   "registry_sha256": "28aa486e51c72e8c74aff88d77d5db2b438ca87ece77c0aa35a5bab0aab06788",
   "required_models": [
diff --git a/configs/test_evaluation_x1r.json b/configs/test_evaluation_x1r.json
index d245855..da6cc5a 100644
--- a/configs/test_evaluation_x1r.json
+++ b/configs/test_evaluation_x1r.json
@@ -1,7 +1,7 @@
 {
   "schema_version": 1,
   "decision": "D035",
-  "test_gate_open": false,
+  "test_gate_open": true,
   "registry_path": "reports/model_registry_x1r.json",
   "registry_sha256": "d5e404ef6eaec0aa67324c6d4838455aefb9e5dfb9aee4bbbc7ff93bb3bd8d09",
   "required_models": [
```

## 2. Danh sách 5 file cấp phép test (18 mô hình, 36 lượt)

| File cấp phép (`reports/test_permits/`) | Quyết định | Mô hình | Số lượt | SHA-256 file | `permit_sha256` |
|---|---|---|---:|---|---|
| `permit_test_v1_b0.json` | `D032` | `B0-v2-seed2026`, `B0-v2-seed2027`, `B0-v2-seed2028` | 12 | `bc271d0a0a254db74ccf354c008991069906f84b8c75bffb25edb18fe5c5434d` | `487886e4bc9d1a3d0d56c84454ff39ca158aa45d72c29db11e1a4d8ea4984487` |
| `permit_test_v1_xlsr.json` | `D032` | `X0-seed2026`, `X0-seed2027`, `X0-seed2028`, `X1-L8-lr3e-5-seed2026`, `X1-L8-lr3e-5-seed2027`, `X1-L8-lr3e-5-seed2028` | 15 | `fad4fb9b709cb5f44e4b1b9f98124f2f6c0bd1141841fcdaf2f8a21a839306fd` | `26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb` |
| `permit_test_x1r.json` | `D035` | `X1-L8-lr3e-5-lp7k-seed2026`, `X1-L8-lr3e-5-lp7k-seed2027`, `X1-L8-lr3e-5-lp7k-seed2028` | 3 | `512ad673c5a758f26ce5b913996ca6f1bf0f11567a26dc2df9cc9a78bb1f21ec` | `f953d0609db1398d4b55692178d27d3ac4cde6183066c0d82e6b4465dd9986c9` |
| `permit_test_scale2_b0.json` | `D036` | `scale2-B0-v2-seed2026`, `scale2-B0-v2-seed2027`, `scale2-B0-v2-seed2028` | 3 | `cb69b3d75fce7b30bc6206ee327a9f14fe67663e1908463408497e1deee70ffa` | `a151aba172d27f31806edbe95a3ebc9e39665e136698b6525a41f8534ba053b9` |
| `permit_test_scale2_xlsr.json` | `D036` | `scale2-X1-L8-lr3e-5-seed2026`, `scale2-X1-L8-lr3e-5-seed2027`, `scale2-X1-L8-lr3e-5-seed2028` | 3 | `37ead83d7c9d4fa8116edfeae8eff65b38aa2c28540a5730f52ace5eb795b4b7` | `5196e0a5c6f48b41d7bbbef75aa8bcc68db5619eb5a888d39a3aa06c0183bf6c` |

## 3. Danh sách 18 khóa một lần (`.cache/test_once*` và bản sao `reports/test_permits/locks/`)

| # | `model_id` | Họ | Đường dẫn khóa gốc | Bản sao bền vững | SHA-256 |
|---:|---|---|---|---|---|
| 1 | `B0-v2-seed2026` | `B0-v2` | `.cache/test_once/B0-v2-seed2026.lock` | `reports/test_permits/locks/test_once/B0-v2-seed2026.lock` | `33b29121a1a5edf00767be0f35525add7a13939f6e586d8799a8c2b280da31be` |
| 2 | `B0-v2-seed2027` | `B0-v2` | `.cache/test_once/B0-v2-seed2027.lock` | `reports/test_permits/locks/test_once/B0-v2-seed2027.lock` | `1d7cae5f72aef66294f65e46bc48303520b32f150e8c84e7b68afc03f3bedfda` |
| 3 | `B0-v2-seed2028` | `B0-v2` | `.cache/test_once/B0-v2-seed2028.lock` | `reports/test_permits/locks/test_once/B0-v2-seed2028.lock` | `0afcc0f40d5cc0c31fadda427e4fe8edb786e2e8018b60020334a967246aae32` |
| 4 | `X0-seed2026` | `X0` | `.cache/test_once/X0-seed2026.lock` | `reports/test_permits/locks/test_once/X0-seed2026.lock` | `ea172e228a3f5eb97167a36d29f96c83e08ac3f8a2e8895898c9a5cefe28528a` |
| 5 | `X0-seed2027` | `X0` | `.cache/test_once/X0-seed2027.lock` | `reports/test_permits/locks/test_once/X0-seed2027.lock` | `a3c185f505d29021cb1efbd30b311f9667bcd37f1c4f8cabccbeacfaf9014d10` |
| 6 | `X0-seed2028` | `X0` | `.cache/test_once/X0-seed2028.lock` | `reports/test_permits/locks/test_once/X0-seed2028.lock` | `4f45d973ebc2ebe52a6a09854e2f94a209b39703d4d2fc5fa717ff48bc6c695e` |
| 7 | `X1-L8-lr3e-5-seed2026` | `X1` | `.cache/test_once/X1-L8-lr3e-5-seed2026.lock` | `reports/test_permits/locks/test_once/X1-L8-lr3e-5-seed2026.lock` | `70c0668186aa8f6c8734b3160ca0f0a637248b408051e5c281d113219feccd6e` |
| 8 | `X1-L8-lr3e-5-seed2027` | `X1` | `.cache/test_once/X1-L8-lr3e-5-seed2027.lock` | `reports/test_permits/locks/test_once/X1-L8-lr3e-5-seed2027.lock` | `9283e98a0a22410c7106eb460f7dd3a07dc92fa33db16a4d64b796c09837c1b6` |
| 9 | `X1-L8-lr3e-5-seed2028` | `X1` | `.cache/test_once/X1-L8-lr3e-5-seed2028.lock` | `reports/test_permits/locks/test_once/X1-L8-lr3e-5-seed2028.lock` | `b6f3821f205a5c8618d94d37ac7abf4726e60532d4dd89f6f751496f3ee78473` |
| 10 | `X1-L8-lr3e-5-lp7k-seed2026` | `X1R` | `.cache/test_once_x1r/X1-L8-lr3e-5-lp7k-seed2026.lock` | `reports/test_permits/locks/test_once_x1r/X1-L8-lr3e-5-lp7k-seed2026.lock` | `8b9fb3972cb2c0460e8bf1fbceb24e6227b024760006367abeb8459a9f6c7152` |
| 11 | `X1-L8-lr3e-5-lp7k-seed2027` | `X1R` | `.cache/test_once_x1r/X1-L8-lr3e-5-lp7k-seed2027.lock` | `reports/test_permits/locks/test_once_x1r/X1-L8-lr3e-5-lp7k-seed2027.lock` | `9b542d83f9058e128c8333e487bdba5dd196e52e3f5a859eb6382a06f28d7a11` |
| 12 | `X1-L8-lr3e-5-lp7k-seed2028` | `X1R` | `.cache/test_once_x1r/X1-L8-lr3e-5-lp7k-seed2028.lock` | `reports/test_permits/locks/test_once_x1r/X1-L8-lr3e-5-lp7k-seed2028.lock` | `52787cc145cbe52eeb8b2dec95ddb4bd0100d15e6b5f4dfa80d9fcc46d860f0e` |
| 13 | `scale2-B0-v2-seed2026` | `B0-v2-scale2` | `.cache/test_once_scale2/scale2-B0-v2-seed2026.lock` | `reports/test_permits/locks/test_once_scale2/scale2-B0-v2-seed2026.lock` | `855c4e4847cf5c1b446d6ea3c31d7962ad96f5172818bb30ff8109766a6f5621` |
| 14 | `scale2-B0-v2-seed2027` | `B0-v2-scale2` | `.cache/test_once_scale2/scale2-B0-v2-seed2027.lock` | `reports/test_permits/locks/test_once_scale2/scale2-B0-v2-seed2027.lock` | `b2915746114ca0c3e475d99f088af2c69dd58c94804c555eb1225f81eeadafe9` |
| 15 | `scale2-B0-v2-seed2028` | `B0-v2-scale2` | `.cache/test_once_scale2/scale2-B0-v2-seed2028.lock` | `reports/test_permits/locks/test_once_scale2/scale2-B0-v2-seed2028.lock` | `285bab7a810640379d50bc25688473dbb1caf256ac3a3cef13712f72affc63b8` |
| 16 | `scale2-X1-L8-lr3e-5-seed2026` | `X1-scale2` | `.cache/test_once_scale2/scale2-X1-L8-lr3e-5-seed2026.lock` | `reports/test_permits/locks/test_once_scale2/scale2-X1-L8-lr3e-5-seed2026.lock` | `53117da9e730c989085d3ca9a251a809e30176e21e97b0445b2cfd8b5cc4df21` |
| 17 | `scale2-X1-L8-lr3e-5-seed2027` | `X1-scale2` | `.cache/test_once_scale2/scale2-X1-L8-lr3e-5-seed2027.lock` | `reports/test_permits/locks/test_once_scale2/scale2-X1-L8-lr3e-5-seed2027.lock` | `9ab07aeb987dc1efbf9c30a6549331734685c2aa1912571efe80fd887379a3c0` |
| 18 | `scale2-X1-L8-lr3e-5-seed2028` | `X1-scale2` | `.cache/test_once_scale2/scale2-X1-L8-lr3e-5-seed2028.lock` | `reports/test_permits/locks/test_once_scale2/scale2-X1-L8-lr3e-5-seed2028.lock` | `cac3f065ad82788cecd55ac58948dfc913d75fdae247f9b93b3640f74d8299fd` |

## 4. Kiểm chứng và sao lưu

- **Kiểm tra cấp phép (`python -I .cache/gate01/check_permits.py`):** đạt (`status=passed`, `5` cấp phép, `18` khóa, `18` mô hình, `36` lượt: `B0-v2` 12 + `X0` 3 + `X1` 12 + `X1R` 3 + `B0-v2-scale2` 3 + `X1-scale2` 3; `cpu_b0` = 15 lượt, `colab_t4_xlsr` = 21 lượt). Log JSON: `.cache/gate01/check_permits.json`.
- **Sao lưu cục bộ:** `reports/test_permits/` gồm 5 cấp phép + 18 khóa + `manifest.json` (SHA-256 `f63c275c00fa6729e76b37173b94ffbe66eaee062c09afc4861dbdf4c9b9cc8a`, tổng 24 file).
- **Upload & đối chiếu Google Drive:** `rclone copy reports/test_permits gdrive:DoAnTTNT_backup/_local_only/2026-11-30/gate01 --immutable` (exit `0`, 24 file mới) và `rclone check ... --one-way` (exit `0`, `0 differences found`, `24 matching files`). Log: `.cache/gate01/rclone_dryrun.log`, `.cache/gate01/rclone_copy.log`, `.cache/gate01/rclone_check.log`.

## 5. Hai hướng dẫn chấm test

- XLS-R trên Colab T4 (12 mô hình / 21 lượt): `docs/guides/colab_test_scoring_t4.md`
- B0-v2 trên CPU cục bộ (6 mô hình / 15 lượt): `docs/guides/b0_test_scoring_cpu.md`

## 6. Sai lệch số học ghi nhận so với prompt giao việc

- Tổng số lượt mô hình × điều kiện thực tế của 18 mô hình là **36 lượt** (`12 B0-v2 + 3 X0 + 12 X1 + 3 X1R + 3 scale2-B0-v2 + 3 scale2-X1`), không phải `39` như prompt nêu.
- Riêng nhóm XLS-R trên Colab T4 gồm **12 mô hình** (`3 X0 + 3 X1 + 3 X1R + 3 scale2-X1`) và **21 lượt** (`3 + 12 + 3 + 3`), không phải `15` mô hình / `30` lượt như prompt nêu.
- Toàn bộ kiểm tra bằng code (`check_permits.py`) và hai tài liệu hướng dẫn dùng con số thực tế tính bằng code (`18` mô hình / `36` lượt; XLS-R `12` mô hình / `21` lượt).
