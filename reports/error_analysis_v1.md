# ERR-01 — Phân tích lỗi hậu nghiệm theo utt_type, người nói và đặc trưng audio

- **Tính chất:** Phân tích hậu nghiệm mô tả (`post_hoc_descriptive`), không dùng để chọn mô hình hay đổi threshold (D032).
- **Thời điểm tạo (UTC):** `2026-12-02T05:53:55.694972+00:00`.
- **Phạm vi dữ liệu (`VSASV-HF-public-snapshot-v1`):**
  - `test-full`: **30.698** mẫu / **162** shard / **171** người nói (chỉ đọc từ 36 file score trong `reports/test_scoring/`).
  - `dev-full`: **38.777** mẫu / **186** shard / **172** người nói (`closed_dev_full_v1`).
- **Bảng EER tổng hợp và CI ghép cặp:** Xem [test_results_v1.md](test_results_v1.md) và [test_results_v1.json](test_results_v1.json) (không chép lại trong báo cáo này).
- **Kiểm tra đầu vào và đối chiếu FPR/FNR:** Đạt 36/36 file score (`complete=true`, 30.698 mẫu, SHA khớp registry, danh sách file đồng nhất); đối chiếu `36` lượt với `test_results_v1.json` cho `max |ΔFPR| = 0.000e+00`, `max |ΔFNR| = 0.000e+00` (≤ `1e-12`).

## T1a. Tỷ lệ lỗi theo utt_type tại threshold dev (TB ± SD qua 3 seed, test-full)

> Ghi chú: Replay (120 mẫu trên test-full) chỉ mang tính mô tả (D032 mục 5).

| Hệ thống | Điều kiện | FPR bonafide | Bỏ sót VC | Bỏ sót AP | Bỏ sót Replay (mô tả) | FNR chung (spoof) |
|---|---|---:|---:|---:|---:|---:|
| B0-v2 | original | 4.55% ± 1.27 | 33.03% ± 1.98 | 0.02% ± 0.02 | 2.78% ± 1.27 | 16.42% ± 1.00 |
| X0 | original | 2.70% ± 0.22 | 8.92% ± 0.38 | 0.31% ± 0.11 | 38.33% ± 5.20 | 4.89% ± 0.21 |
| X1 | original | 1.13% ± 0.26 | 1.55% ± 0.12 | 0.08% ± 0.07 | 5.28% ± 5.55 | 0.85% ± 0.07 |
| X1R (lp7k) | lowpass_7k | 0.82% ± 0.02 | 1.85% ± 0.67 | 0.06% ± 0.08 | 11.11% ± 7.28 | 1.04% ± 0.38 |
| B0-v2 ×2 | original | 4.37% ± 0.79 | 16.94% ± 5.11 | 0.03% ± 0.03 | 5.83% ± 4.41 | 8.46% ± 2.54 |
| X1 ×2 | original | 0.40% ± 0.10 | 1.12% ± 0.47 | 0.04% ± 0.01 | 10.56% ± 5.55 | 0.66% ± 0.21 |

### Chi tiết T1a theo từng seed

| Model ID | Điều kiện | Threshold dev | FPR bonafide | Bỏ sót VC | Bỏ sót AP | Bỏ sót Replay (mô tả) | FNR chung |
|---|---|---:|---:|---:|---:|---:|---:|
| B0-v2-seed2026 | original | 0.00996024 | 5.25% | 33.80% | 0.01% | 2.50% | 16.79% |
| B0-v2-seed2027 | original | 0.145916 | 3.08% | 34.52% | 0.04% | 4.17% | 17.17% |
| B0-v2-seed2028 | original | 0.000255035 | 5.32% | 30.78% | 0.01% | 1.67% | 15.29% |
| X0-seed2026 | original | 0.380554 | 2.50% | 9.35% | 0.43% | 34.17% | 5.13% |
| X0-seed2027 | original | 0.565132 | 2.66% | 8.79% | 0.26% | 36.67% | 4.78% |
| X0-seed2028 | original | 0.548801 | 2.94% | 8.63% | 0.23% | 44.17% | 4.75% |
| X1-L8-lr3e-5-seed2026 | original | 0.000157672 | 1.38% | 1.51% | 0.01% | 2.50% | 0.77% |
| X1-L8-lr3e-5-seed2027 | original | 0.312245 | 1.14% | 1.68% | 0.15% | 1.67% | 0.92% |
| X1-L8-lr3e-5-seed2028 | original | 0.126886 | 0.86% | 1.45% | 0.07% | 11.67% | 0.85% |
| X1-L8-lr3e-5-lp7k-seed2026 | lowpass_7k | 1.31292e-06 | 0.84% | 1.34% | 0.01% | 5.00% | 0.71% |
| X1-L8-lr3e-5-lp7k-seed2027 | lowpass_7k | 0.00121282 | 0.81% | 1.60% | 0.15% | 9.17% | 0.94% |
| X1-L8-lr3e-5-lp7k-seed2028 | lowpass_7k | 0.829033 | 0.81% | 2.61% | 0.01% | 19.17% | 1.46% |
| scale2-B0-v2-seed2026 | original | 0.0520943 | 5.24% | 21.07% | 0.05% | 2.50% | 10.50% |
| scale2-B0-v2-seed2027 | original | 0.00642186 | 3.70% | 11.22% | 0.03% | 4.17% | 5.61% |
| scale2-B0-v2-seed2028 | original | 3.27324e-05 | 4.17% | 18.53% | 0.00% | 10.83% | 9.28% |
| scale2-X1-L8-lr3e-5-seed2026 | original | 0.39679 | 0.45% | 0.96% | 0.04% | 16.67% | 0.63% |
| scale2-X1-L8-lr3e-5-seed2027 | original | 0.0578256 | 0.28% | 1.64% | 0.03% | 5.83% | 0.88% |
| scale2-X1-L8-lr3e-5-seed2028 | original | 0.0753727 | 0.46% | 0.75% | 0.04% | 9.17% | 0.46% |

## T1b. Phân tích lỗi theo người nói (171 người nói, test-full)

> Quy tắc top 10%: `top_k = max(1, ceil(0.10 * 171)) = 18` người nói có nhiều lỗi nhất.

| Hệ thống | Số người nói có ≥ 1 lỗi (TB ± SD / gộp 3 seed) | Tỷ trọng lỗi của top 10% người nói (TB ± SD / gộp) | Trung vị tỷ lệ lỗi/người nói (gộp) | P90 / Max tỷ lệ lỗi/người nói (gộp) |
|---|---|---|---|---|
| B0-v2 | 86.0 ± 3.6 / 106 | 88.90% ± 1.76 / 88.03% | 1.18% | 20.43% / 66.67% |
| X0 | 65.0 ± 2.6 / 71 | 93.12% ± 0.78 / 93.09% | 0.00% | 10.67% / 100.00% |
| X1 | 37.0 ± 5.3 / 49 | 92.62% ± 2.09 / 91.79% | 0.00% | 1.92% / 100.00% |
| X1R (lp7k) | 35.3 ± 1.5 / 48 | 92.69% ± 1.14 / 91.54% | 0.00% | 2.32% / 100.00% |
| B0-v2 ×2 | 83.7 ± 6.7 / 107 | 85.65% ± 1.87 / 83.53% | 0.73% | 17.65% / 100.00% |
| X1 ×2 | 20.3 ± 2.1 / 31 | 98.63% ± 1.24 / 96.48% | 0.00% | 0.62% / 100.00% |

### Top 10 người nói nhiều lỗi nhất (gộp 3 seed mỗi hệ thống)

#### B0-v2 (tổng lỗi gộp 3 seed: 9.473)

| Hạng | speaker_id | Tổng lượt (3 seed) | Tổng lỗi | Tỷ lệ lỗi | Lỗi theo utt_type (mẫu: lỗi) |
|---:|---|---:|---:|---:|---|
| 1 | `id01022` | 18150 | 2588 | 14.26% | bonafide=0/6, voice_conversion=2588/9072, adversarial_attack=0/9072 |
| 2 | `id01023` | 1962 | 898 | 45.77% | bonafide=5/24, voice_conversion=893/969, adversarial_attack=0/969 |
| 3 | `id01035` | 2085 | 851 | 40.82% | bonafide=0/3, voice_conversion=851/1041, adversarial_attack=0/1041 |
| 4 | `id00973` | 1782 | 647 | 36.31% | bonafide=2/336, voice_conversion=645/723, adversarial_attack=0/723 |
| 5 | `id01095` | 5217 | 558 | 10.70% | bonafide=6/9, voice_conversion=552/2604, adversarial_attack=0/2604 |
| 6 | `id01051` | 1743 | 385 | 22.09% | bonafide=3/15, voice_conversion=382/864, adversarial_attack=0/864 |
| 7 | `id00408` | 1257 | 375 | 29.83% | bonafide=0/117, voice_conversion=375/570, adversarial_attack=0/570 |
| 8 | `id01102` | 3912 | 335 | 8.56% | bonafide=260/750, voice_conversion=75/1581, adversarial_attack=0/1581 |
| 9 | `id00573` | 1248 | 278 | 22.28% | bonafide=278/1248 |
| 10 | `id01120` | 5040 | 243 | 4.82% | bonafide=162/540, voice_conversion=81/2250, adversarial_attack=0/2250 |

#### X0 (tổng lỗi gộp 3 seed: 3.460)

| Hạng | speaker_id | Tổng lượt (3 seed) | Tổng lỗi | Tỷ lệ lỗi | Lỗi theo utt_type (mẫu: lỗi) |
|---:|---|---:|---:|---:|---|
| 1 | `id00408` | 1257 | 579 | 46.06% | bonafide=0/117, voice_conversion=553/570, adversarial_attack=26/570 |
| 2 | `id00947` | 1245 | 577 | 46.35% | bonafide=0/75, voice_conversion=561/585, adversarial_attack=16/585 |
| 3 | `id01120` | 5040 | 434 | 8.61% | bonafide=355/540, voice_conversion=79/2250, adversarial_attack=0/2250 |
| 4 | `id01102` | 3912 | 410 | 10.48% | bonafide=407/750, voice_conversion=3/1581, adversarial_attack=0/1581 |
| 5 | `id00973` | 1782 | 315 | 17.68% | bonafide=3/336, voice_conversion=301/723, adversarial_attack=11/723 |
| 6 | `id00964` | 867 | 242 | 27.91% | bonafide=0/267, voice_conversion=227/300, adversarial_attack=15/300 |
| 7 | `id00026` | 453 | 149 | 32.89% | bonafide=149/453 |
| 8 | `id00988` | 834 | 119 | 14.27% | bonafide=0/372, voice_conversion=119/231, adversarial_attack=0/231 |
| 9 | `id01022` | 18150 | 100 | 0.55% | bonafide=0/6, voice_conversion=100/9072, adversarial_attack=0/9072 |
| 10 | `id01137` | 240 | 63 | 26.25% | bonafide=3/120, replay=60/120 |

#### X1 (tổng lỗi gộp 3 seed: 914)

| Hạng | speaker_id | Tổng lượt (3 seed) | Tổng lỗi | Tỷ lệ lỗi | Lỗi theo utt_type (mẫu: lỗi) |
|---:|---|---:|---:|---:|---|
| 1 | `id00947` | 1245 | 197 | 15.82% | bonafide=0/75, voice_conversion=194/585, adversarial_attack=3/585 |
| 2 | `id00026` | 453 | 184 | 40.62% | bonafide=184/453 |
| 3 | `id01120` | 5040 | 125 | 2.48% | bonafide=113/540, voice_conversion=12/2250, adversarial_attack=0/2250 |
| 4 | `id00408` | 1257 | 57 | 4.53% | bonafide=0/117, voice_conversion=48/570, adversarial_attack=9/570 |
| 5 | `id00809` | 288 | 44 | 15.28% | bonafide=44/288 |
| 6 | `id00988` | 834 | 40 | 4.80% | bonafide=0/372, voice_conversion=40/231, adversarial_attack=0/231 |
| 7 | `id00964` | 867 | 36 | 4.15% | bonafide=0/267, voice_conversion=34/300, adversarial_attack=2/300 |
| 8 | `id00348` | 3879 | 26 | 0.67% | bonafide=26/3879 |
| 9 | `id01102` | 3912 | 24 | 0.61% | bonafide=23/750, voice_conversion=1/1581, adversarial_attack=0/1581 |
| 10 | `id01138` | 240 | 21 | 8.75% | bonafide=5/120, replay=16/120 |

#### X1R (lp7k) (tổng lỗi gộp 3 seed: 851)

| Hạng | speaker_id | Tổng lượt (3 seed) | Tổng lỗi | Tỷ lệ lỗi | Lỗi theo utt_type (mẫu: lỗi) |
|---:|---|---:|---:|---:|---|
| 1 | `id00947` | 1245 | 187 | 15.02% | bonafide=0/75, voice_conversion=186/585, adversarial_attack=1/585 |
| 2 | `id00026` | 453 | 134 | 29.58% | bonafide=134/453 |
| 3 | `id00408` | 1257 | 87 | 6.92% | bonafide=0/117, voice_conversion=86/570, adversarial_attack=1/570 |
| 4 | `id01120` | 5040 | 82 | 1.63% | bonafide=47/540, voice_conversion=35/2250, adversarial_attack=0/2250 |
| 5 | `id00964` | 867 | 64 | 7.38% | bonafide=0/267, voice_conversion=57/300, adversarial_attack=7/300 |
| 6 | `id00135` | 867 | 44 | 5.07% | bonafide=44/867 |
| 7 | `id00988` | 834 | 39 | 4.68% | bonafide=0/372, voice_conversion=39/231, adversarial_attack=0/231 |
| 8 | `id00809` | 288 | 27 | 9.38% | bonafide=27/288 |
| 9 | `id00323` | 366 | 22 | 6.01% | bonafide=22/366 |
| 10 | `id01138` | 240 | 17 | 7.08% | bonafide=1/120, replay=16/120 |

#### B0-v2 ×2 (tổng lỗi gộp 3 seed: 5.846)

| Hạng | speaker_id | Tổng lượt (3 seed) | Tổng lỗi | Tỷ lệ lỗi | Lỗi theo utt_type (mẫu: lỗi) |
|---:|---|---:|---:|---:|---|
| 1 | `id01023` | 1962 | 841 | 42.86% | bonafide=5/24, voice_conversion=836/969, adversarial_attack=0/969 |
| 2 | `id01102` | 3912 | 614 | 15.70% | bonafide=534/750, voice_conversion=80/1581, adversarial_attack=0/1581 |
| 3 | `id01022` | 18150 | 568 | 3.13% | bonafide=1/6, voice_conversion=567/9072, adversarial_attack=0/9072 |
| 4 | `id00973` | 1782 | 437 | 24.52% | bonafide=1/336, voice_conversion=435/723, adversarial_attack=1/723 |
| 5 | `id01051` | 1743 | 391 | 22.43% | bonafide=2/15, voice_conversion=388/864, adversarial_attack=1/864 |
| 6 | `id01120` | 5040 | 382 | 7.58% | bonafide=7/540, voice_conversion=375/2250, adversarial_attack=0/2250 |
| 7 | `id01035` | 2085 | 361 | 17.31% | bonafide=1/3, voice_conversion=360/1041, adversarial_attack=0/1041 |
| 8 | `id01053` | 603 | 191 | 31.67% | bonafide=0/27, voice_conversion=190/288, adversarial_attack=1/288 |
| 9 | `id00408` | 1257 | 188 | 14.96% | bonafide=0/117, voice_conversion=188/570, adversarial_attack=0/570 |
| 10 | `id00988` | 834 | 156 | 18.71% | bonafide=156/372, voice_conversion=0/231, adversarial_attack=0/231 |

#### X1 ×2 (tổng lỗi gộp 3 seed: 483)

| Hạng | speaker_id | Tổng lượt (3 seed) | Tổng lỗi | Tỷ lệ lỗi | Lỗi theo utt_type (mẫu: lỗi) |
|---:|---|---:|---:|---:|---|
| 1 | `id00947` | 1245 | 166 | 13.33% | bonafide=0/75, voice_conversion=165/585, adversarial_attack=1/585 |
| 2 | `id00026` | 453 | 106 | 23.40% | bonafide=106/453 |
| 3 | `id01120` | 5040 | 52 | 1.03% | bonafide=0/540, voice_conversion=52/2250, adversarial_attack=0/2250 |
| 4 | `id00135` | 867 | 29 | 3.34% | bonafide=29/867 |
| 5 | `id00408` | 1257 | 24 | 1.91% | bonafide=0/117, voice_conversion=20/570, adversarial_attack=4/570 |
| 6 | `id01138` | 240 | 22 | 9.17% | bonafide=1/120, replay=21/120 |
| 7 | `id00809` | 288 | 12 | 4.17% | bonafide=12/288 |
| 8 | `id01129` | 240 | 10 | 4.17% | bonafide=0/120, replay=10/120 |
| 9 | `id01137` | 240 | 8 | 3.33% | bonafide=1/120, replay=7/120 |
| 10 | `id00836` | 6 | 6 | 100.00% | bonafide=6/6 |

## T1c. Độ ổn định giữa 3 seed (số mẫu sai 1/3, 2/3, 3/3 seed)

| Hệ thống | Đúng 3/3 (0 lỗi) | Sai 1/3 seed | Sai 2/3 seed | Sai cả 3/3 seed | Sai ≥ 1/3 seed | Sai 3/3 theo loại (BF / VC / AP / Replay) |
|---|---:|---:|---:|---:|---:|---|
| B0-v2 | 26.159 | 1.423 | 1.298 | 1.818 | 4.539 | 248 / 1567 / 1 / 2 |
| X0 | 29.407 | 149 | 115 | 1.027 | 1.291 | 369 / 604 / 16 / 38 |
| X1 | 30.169 | 273 | 127 | 129 | 529 | 77 / 50 / 0 / 2 |
| X1R (lp7k) | 30.196 | 261 | 133 | 108 | 502 | 46 / 56 / 0 / 6 |
| B0-v2 ×2 | 27.458 | 1.541 | 792 | 907 | 3.240 | 344 / 561 / 0 / 2 |
| X1 ×2 | 30.420 | 149 | 53 | 76 | 278 | 33 / 35 / 2 / 6 |

## T1d. Chồng lấn tập lỗi 3/3 seed giữa các hệ thống

| Hệ thống A \ B (Giao / Jaccard) | B0-v2 | X0 | X1 | X1R (lp7k) | B0-v2 ×2 | X1 ×2 |
|---|---:|---:|---:|---:|---:|---:|
| **B0-v2** (n=1818) | 1818 (1.000) | 222 (0.085) | 15 (0.008) | 14 (0.007) | 601 (0.283) | 9 (0.005) |
| **X0** (n=1027) | 222 (0.085) | 1027 (1.000) | 93 (0.087) | 86 (0.082) | 151 (0.085) | 55 (0.052) |
| **X1** (n=129) | 15 (0.008) | 93 (0.087) | 129 (1.000) | 69 (0.411) | 8 (0.008) | 59 (0.404) |
| **X1R (lp7k)** (n=108) | 14 (0.007) | 86 (0.082) | 69 (0.411) | 108 (1.000) | 6 (0.006) | 50 (0.373) |
| **B0-v2 ×2** (n=907) | 601 (0.283) | 151 (0.085) | 8 (0.008) | 6 (0.006) | 907 (1.000) | 8 (0.008) |
| **X1 ×2** (n=76) | 9 (0.005) | 55 (0.052) | 59 (0.404) | 50 (0.373) | 8 (0.008) | 76 (1.000) |

- **Tỷ lệ lỗi 3/3 seed của X1 nằm trong lỗi 3/3 seed của B0-v2:** 15/129 (**11.63%**, Jaccard = 0.0078).
- **Tỷ lệ lỗi 3/3 seed của X1 ×2 nằm trong lỗi 3/3 seed của B0-v2 ×2:** 8/76 (**10.53%**, Jaccard = 0.0082).

## T1e. Mẫu khó (sai ở mọi seed của cả X1, X1R và X1 ×2)

- **Tổng số mẫu khó:** **46** mẫu trên **8** người nói.
- **Phân bố theo utt_type:** bonafide=25, voice_conversion=19, adversarial_attack=0, replay=2 (mô tả).
- **Phân bố người nói (top 10):** `id00947` (19), `id00026` (16), `id00135` (3), `id00836` (2), `id01002` (2), `id01138` (2), `id00044` (1), `id00809` (1).

### Danh sách mẫu khó (hiển thị 30/46 mẫu; xem đầy đủ 9 score từng mô hình trong JSON)

| # | file | speaker_id | utt_type | X1 (2026/27/28) | X1R (2026/27/28) | X1 ×2 (2026/27/28) |
|---:|---|---|---|---|---|---|
| 1 | `id00026/00004.wav` | `id00026` | bonafide | 1 / 1 / 0.9849 | 1 / 1 / 1 | 0.8862 / 0.5838 / 0.833 |
| 2 | `id00026/00017.wav` | `id00026` | bonafide | 0.9948 / 1 / 0.599 | 0.9996 / 0.9752 / 1 | 0.8993 / 0.601 / 0.9932 |
| 3 | `id00026/00029.wav` | `id00026` | bonafide | 0.2722 / 1 / 0.5302 | 7.412e-05 / 0.08712 / 0.9835 | 0.9471 / 0.1243 / 0.3752 |
| 4 | `id00026/00038.wav` | `id00026` | bonafide | 1 / 1 / 1 | 0.9999 / 1 / 1 | 1 / 1 / 0.9966 |
| 5 | `id00026/00040.wav` | `id00026` | bonafide | 1 / 1 / 1 | 1 / 1 / 1 | 0.994 / 0.9998 / 0.9986 |
| 6 | `id00026/00041.wav` | `id00026` | bonafide | 1 / 1 / 1 | 1 / 1 / 1 | 0.9959 / 0.9945 / 0.9593 |
| 7 | `id00026/00055.wav` | `id00026` | bonafide | 0.9974 / 1 / 0.8863 | 1 / 0.998 / 1 | 0.9123 / 0.9144 / 0.9248 |
| 8 | `id00026/00060.wav` | `id00026` | bonafide | 1 / 1 / 1 | 1 / 1 / 1 | 0.9679 / 0.1697 / 0.3442 |
| 9 | `id00026/00064.wav` | `id00026` | bonafide | 0.9992 / 1 / 0.8219 | 1 / 0.9997 / 1 | 0.7501 / 0.9994 / 0.9012 |
| 10 | `id00026/00090.wav` | `id00026` | bonafide | 1 / 1 / 0.9989 | 0.00109 / 0.9927 / 0.9998 | 0.9099 / 0.9908 / 0.599 |
| 11 | `id00026/00092.wav` | `id00026` | bonafide | 0.9996 / 0.991 / 0.7738 | 3.358e-06 / 0.9788 / 0.9998 | 0.8548 / 0.1189 / 0.4708 |
| 12 | `id00026/00098.wav` | `id00026` | bonafide | 0.9024 / 1 / 0.5079 | 0.01198 / 0.03526 / 1 | 0.9464 / 0.9672 / 0.9268 |
| 13 | `id00026/00100.wav` | `id00026` | bonafide | 1 / 1 / 0.9999 | 0.7207 / 1 / 1 | 0.9937 / 0.9981 / 0.9607 |
| 14 | `id00026/00113.wav` | `id00026` | bonafide | 1 / 1 / 0.643 | 0.9996 / 0.9989 / 0.9995 | 0.8931 / 1 / 0.9988 |
| 15 | `id00026/00133.wav` | `id00026` | bonafide | 0.9997 / 1 / 0.9979 | 1 / 0.9953 / 1 | 0.9894 / 0.9998 / 0.9291 |
| 16 | `id00026/00146.wav` | `id00026` | bonafide | 1 / 1 / 0.9994 | 0.9837 / 0.9999 / 1 | 0.9983 / 0.9992 / 0.9307 |
| 17 | `id00044/00115.wav` | `id00044` | bonafide | 0.9982 / 0.9961 / 0.5884 | 0.9998 / 0.008595 / 1 | 1 / 0.9999 / 0.6816 |
| 18 | `id00135/00006.wav` | `id00135` | bonafide | 0.9999 / 1 / 1 | 0.9999 / 0.6555 / 1 | 0.9996 / 0.9998 / 0.6924 |
| 19 | `id00135/00008.wav` | `id00135` | bonafide | 1 / 1 / 1 | 0.9991 / 0.9999 / 1 | 0.9969 / 0.9999 / 0.8054 |
| 20 | `id00135/00010.wav` | `id00135` | bonafide | 1 / 1 / 1 | 0.9985 / 1 / 1 | 0.8946 / 1 / 0.8134 |
| 21 | `id00809/00081.wav` | `id00809` | bonafide | 0.005378 / 1 / 0.626 | 0.0001902 / 0.01612 / 0.9929 | 0.9239 / 0.1752 / 0.6896 |
| 22 | `id00836/00000.wav` | `id00836` | bonafide | 1 / 1 / 0.9936 | 0.9998 / 0.8219 / 1 | 1 / 1 / 1 |
| 23 | `id00836/00001.wav` | `id00836` | bonafide | 0.9899 / 1 / 0.6509 | 0.9958 / 0.008167 / 1 | 1 / 1 / 0.4052 |
| 24 | `id00947/voice_conversion/id00947_vc_00008.wav` | `id00947` | voice_conversion | 7.295e-07 / 1.209e-05 / 0.0003454 | 5.316e-08 / 4.368e-07 / 1.079e-08 | 0.00304 / 2.384e-08 / 0.0008111 |
| 25 | `id00947/voice_conversion/id00947_vc_00011.wav` | `id00947` | voice_conversion | 8.369e-07 / 4.188e-06 / 0.001728 | 5.149e-08 / 6.5e-08 / 1.038e-08 | 0.002266 / 2.687e-07 / 0.0001941 |
| 26 | `id00947/voice_conversion/id00947_vc_00022.wav` | `id00947` | voice_conversion | 1.164e-06 / 0.0002904 / 0.002356 | 4.561e-08 / 8.982e-06 / 5.475e-07 | 0.04255 / 1.443e-07 / 0.005288 |
| 27 | `id00947/voice_conversion/id00947_vc_00029.wav` | `id00947` | voice_conversion | 1.388e-06 / 1.924e-05 / 0.006111 | 4.702e-08 / 1.386e-07 / 8.206e-09 | 0.00188 / 5.879e-08 / 0.0008185 |
| 28 | `id00947/voice_conversion/id00947_vc_00033.wav` | `id00947` | voice_conversion | 2.923e-06 / 3.529e-05 / 0.0186 | 4.322e-08 / 0.001022 / 0.06414 | 0.2936 / 2.907e-07 / 0.02968 |
| 29 | `id00947/voice_conversion/id00947_vc_00047.wav` | `id00947` | voice_conversion | 2.107e-06 / 0.0008996 / 0.007462 | 4.481e-08 / 9.498e-08 / 1.119e-08 | 0.01668 / 3.111e-08 / 2.825e-05 |
| 30 | `id00947/voice_conversion/id00947_vc_00058.wav` | `id00947` | voice_conversion | 7.244e-07 / 3.064e-06 / 3.374e-06 | 5.169e-08 / 3.255e-08 / 6.854e-09 | 9.066e-08 / 2.286e-10 / 2.076e-05 |

## T1f. Phân vị raw_logit theo utt_type (gộp 3 seed)

| Hệ thống | utt_type | Số bản ghi (3 seed) | p5 | p25 | p50 (trung vị) | p75 | p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| B0-v2 | bonafide | 47.568 | -48.581 | -27.511 | -17.648 | -11.213 | -4.313 |
| B0-v2 | voice_conversion | 22.083 | -14.821 | -6.006 | -1.099 | 3.567 | 12.297 |
| B0-v2 | adversarial_attack | 22.083 | 3.711 | 7.206 | 9.535 | 12.889 | 18.189 |
| B0-v2 | replay (mô tả) | 360 | -3.386 | 1.102 | 4.167 | 8.045 | 15.261 |
| X0 | bonafide | 47.568 | -8.137 | -6.472 | -5.448 | -4.210 | -1.261 |
| X0 | voice_conversion | 22.083 | -1.716 | 2.348 | 3.934 | 5.320 | 7.051 |
| X0 | adversarial_attack | 22.083 | 3.557 | 6.864 | 8.267 | 9.445 | 11.082 |
| X0 | replay (mô tả) | 360 | -2.649 | -0.803 | 0.554 | 1.565 | 2.906 |
| X1 | bonafide | 47.568 | -14.120 | -14.007 | -13.343 | -12.585 | -9.640 |
| X1 | voice_conversion | 22.083 | 3.055 | 12.115 | 13.126 | 18.299 | 18.709 |
| X1 | adversarial_attack | 22.083 | 12.793 | 13.006 | 13.776 | 18.894 | 19.379 |
| X1 | replay (mô tả) | 360 | -3.139 | 5.165 | 11.703 | 17.600 | 18.299 |
| X1R (lp7k) | bonafide | 47.568 | -18.845 | -18.575 | -17.125 | -16.679 | -16.346 |
| X1R (lp7k) | voice_conversion | 22.083 | 4.043 | 12.693 | 13.323 | 14.704 | 15.835 |
| X1R (lp7k) | adversarial_attack | 22.083 | 12.694 | 13.842 | 14.601 | 15.502 | 16.508 |
| X1R (lp7k) | replay (mô tả) | 360 | -12.043 | 3.824 | 11.121 | 12.590 | 15.347 |
| B0-v2 ×2 | bonafide | 47.568 | -77.392 | -40.274 | -24.247 | -14.290 | -5.055 |
| B0-v2 ×2 | voice_conversion | 22.083 | -15.509 | -3.159 | 3.235 | 13.489 | 37.098 |
| B0-v2 ×2 | adversarial_attack | 22.083 | 3.163 | 7.268 | 14.128 | 23.422 | 36.460 |
| B0-v2 ×2 | replay (mô tả) | 360 | -8.094 | -0.345 | 3.160 | 9.357 | 25.980 |
| X1 ×2 | bonafide | 47.568 | -23.629 | -22.855 | -17.295 | -10.740 | -10.366 |
| X1 ×2 | voice_conversion | 22.083 | 4.728 | 11.625 | 14.093 | 17.162 | 19.856 |
| X1 ×2 | adversarial_attack | 22.083 | 12.181 | 12.643 | 15.830 | 19.667 | 20.241 |
| X1 ×2 | replay (mô tả) | 360 | -6.022 | 0.988 | 5.712 | 10.213 | 13.400 |

## T2. Số mẫu đổi quyết định so với original dưới band-limit (chỉ mô tả, test-full)

> test-full, band-limit chỉ mô tả; không dùng để chọn mô hình, threshold hoặc suy nhân quả tuyệt đối (D031, D032 mục 6).

| Hệ thống | Điều kiện | Tổng đổi QĐ (TB ± SD) | BF→Spoof (TB ± SD) | Spoof→BF (TB ± SD) | VC Spoof→BF | AP Spoof→BF | Replay (mô tả) tổng đổi |
|---|---|---:|---:|---:|---:|---:|---:|
| B0-v2 | roundtrip_40k | 1343.7 ± 203.0 | 1311.7 ± 199.0 | 32.0 ± 4.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| B0-v2 | lowpass_7k | 5103.7 ± 3258.9 | 1356.3 ± 590.7 | 3747.3 ± 3846.5 | 672.0 ± 39.1 | 2807.0 ± 3705.6 | 44.7 ± 15.6 |
| B0-v2 | lowpass_4k | 11524.0 ± 879.0 | 41.0 ± 63.2 | 11483.0 ± 941.3 | 3323.0 ± 695.1 | 7359.3 ± 1.2 | 114.3 ± 5.5 |
| X1 | roundtrip_40k | 44.0 ± 1.7 | 42.0 ± 2.6 | 2.0 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| X1 | lowpass_7k | 156.7 ± 5.8 | 146.3 ± 6.4 | 10.3 ± 0.6 | 1.7 ± 2.1 | 3.7 ± 2.1 | 0.7 ± 0.6 |
| X1 | lowpass_4k | 371.0 ± 21.3 | 321.0 ± 18.2 | 50.0 ± 7.2 | 5.3 ± 4.7 | 35.3 ± 4.5 | 3.7 ± 3.8 |

## D1. Phân bố đặc trưng audio trên dev-full (38.777 mẫu / 186 shard)

- **Cache:** `.cache/err01/dev_audio_features.csv` (dùng lại cache: `không`; thời gian bước D1: `439.01s`).
- **Định nghĩa:** tính trên waveform gốc sau `peak`, trước crop 4 giây (`edge_silence_s` dùng khung 400 mẫu bước 160, lặng khi dB < max − 40 dB theo `trim_edges`).

| utt_type | Số mẫu | duration_s (trung vị [IQR]) | edge_silence_s (trung vị [IQR], >0) | noise_floor_db (trung vị [IQR]) | silence_ratio (trung vị [IQR]) |
|---|---:|---|---|---|---|
| bonafide | 14.151 | 4.440 [5.600] | 0.000 [0.000] (1930/14151) | -26.93 [14.41] | 0.0000 [0.0000] |
| voice_conversion | 12.253 | 4.120 [1.940] | 1.465 [0.880] (11320/12253) | -54.44 [9.87] | 0.3289 [0.2234] |
| adversarial_attack | 12.253 | 4.120 [1.940] | 0.000 [0.000] (133/12253) | -25.04 [3.27] | 0.0000 [0.0000] |
| replay (mô tả) | 120 | 2.944 [1.024] | 0.122 [0.146] (120/120) | -39.99 [9.41] | 0.0421 [0.0507] |

## D2. Tỷ lệ lỗi trên dev-full theo tứ phân vị đặc trưng (TB ± SD qua 3 seed)

> Tứ phân vị tính riêng trong từng lớp (bonafide, voice_conversion): Q1 <= p25, Q2 (p25, p50], Q3 (p50, p75], Q4 > p75. Khi có nhiều giá trị trùng tại 0 (ví dụ `edge_silence_s=0` chiếm >75% bonafide), các khoảng rỗng ghi `—`.

### Lớp bonafide (FPR tại threshold dev)

| Đặc trưng | Nhóm | Khoảng giá trị (số mẫu) | B0-v2 ×1 | X1 ×1 | X1 ×2 |
|---|---|---|---:|---:|---:|
| `duration_s` | Q1 ≤ p25 | [0.84; 2.84] (n=3815) | 8.25% ± 0.24 | 0.96% ± 0.33 | 0.26% ± 0.11 |
| `duration_s` | Q2 (p25, p50] | [2.844; 4.44] (n=3297) | 13.19% ± 1.33 | 0.92% ± 0.20 | 0.36% ± 0.11 |
| `duration_s` | Q3 (p50, p75] | [4.443; 8.44] (n=3571) | 5.83% ± 0.15 | 0.63% ± 0.19 | 0.25% ± 0.10 |
| `duration_s` | Q4 > p75 | [8.506; 39.64] (n=3468) | 5.58% ± 0.87 | 0.58% ± 0.10 | 0.37% ± 0.08 |
| `edge_silence_s` | Q1 ≤ p25 | [0; 0] (n=12221) | 6.97% ± 0.29 | 0.57% ± 0.10 | 0.23% ± 0.08 |
| `edge_silence_s` | Q2 (p25, p50] | rỗng (n=0) | — | — | — |
| `edge_silence_s` | Q3 (p50, p75] | rỗng (n=0) | — | — | — |
| `edge_silence_s` | Q4 > p75 | [0.01; 3.653] (n=1930) | 15.54% ± 1.80 | 2.04% ± 0.12 | 0.81% ± 0.11 |
| `noise_floor_db` | Q1 ≤ p25 | [-115.8; -35.27] (n=3538) | 20.31% ± 1.96 | 2.04% ± 0.15 | 0.76% ± 0.22 |
| `noise_floor_db` | Q2 (p25, p50] | [-35.27; -26.93] (n=3538) | 6.03% ± 0.14 | 0.54% ± 0.12 | 0.15% ± 0.14 |
| `noise_floor_db` | Q3 (p50, p75] | [-26.93; -20.86] (n=3537) | 3.44% ± 0.90 | 0.31% ± 0.22 | 0.14% ± 0.03 |
| `noise_floor_db` | Q4 > p75 | [-20.85; -4.265] (n=3538) | 2.77% ± 0.69 | 0.21% ± 0.16 | 0.19% ± 0.11 |
| `silence_ratio` | Q1 ≤ p25 | [0; 0] (n=12221) | 6.97% ± 0.29 | 0.57% ± 0.10 | 0.23% ± 0.08 |
| `silence_ratio` | Q2 (p25, p50] | rỗng (n=0) | — | — | — |
| `silence_ratio` | Q3 (p50, p75] | rỗng (n=0) | — | — | — |
| `silence_ratio` | Q4 > p75 | [0.0003374; 0.6929] (n=1930) | 15.54% ± 1.80 | 2.04% ± 0.12 | 0.81% ± 0.11 |

### Lớp voice_conversion (tỷ lệ bỏ sót tại threshold dev)

| Đặc trưng | Nhóm | Khoảng giá trị (số mẫu) | B0-v2 ×1 | X1 ×1 | X1 ×2 |
|---|---|---|---:|---:|---:|
| `duration_s` | Q1 ≤ p25 | [0.98; 3.26] (n=3082) | 2.53% ± 0.51 | 0.51% ± 0.13 | 0.36% ± 0.20 |
| `duration_s` | Q2 (p25, p50] | [3.3; 4.12] (n=3173) | 5.37% ± 1.36 | 0.29% ± 0.05 | 0.03% ± 0.03 |
| `duration_s` | Q3 (p50, p75] | [4.14; 5.2] (n=3028) | 17.23% ± 1.69 | 0.50% ± 0.09 | 0.08% ± 0.02 |
| `duration_s` | Q4 > p75 | [5.22; 39.62] (n=2970) | 40.81% ± 1.91 | 4.32% ± 0.65 | 0.83% ± 0.24 |
| `edge_silence_s` | Q1 ≤ p25 | [0; 0.915] (n=3079) | 18.01% ± 1.32 | 5.40% ± 0.89 | 1.15% ± 0.38 |
| `edge_silence_s` | Q2 (p25, p50] | [0.925; 1.465] (n=3073) | 19.19% ± 0.59 | 0.02% ± 0.02 | 0.02% ± 0.04 |
| `edge_silence_s` | Q3 (p50, p75] | [1.475; 1.795] (n=3125) | 15.86% ± 0.37 | 0.02% ± 0.04 | 0.02% ± 0.04 |
| `edge_silence_s` | Q4 > p75 | [1.805; 4.465] (n=2976) | 11.49% ± 0.93 | 0.02% ± 0.04 | 0.08% ± 0.11 |
| `noise_floor_db` | Q1 ≤ p25 | [-113.1; -59.07] (n=3064) | 7.56% ± 1.18 | 0.00% ± 0.00 | 0.04% ± 0.08 |
| `noise_floor_db` | Q2 (p25, p50] | [-59.07; -54.44] (n=3063) | 12.32% ± 0.65 | 0.02% ± 0.04 | 0.04% ± 0.05 |
| `noise_floor_db` | Q3 (p50, p75] | [-54.43; -49.2] (n=3063) | 22.20% ± 1.37 | 0.01% ± 0.02 | 0.05% ± 0.02 |
| `noise_floor_db` | Q4 > p75 | [-49.2; -11.96] (n=3063) | 22.62% ± 2.10 | 5.46% ± 0.87 | 1.13% ± 0.29 |
| `silence_ratio` | Q1 ≤ p25 | [0; 0.2164] (n=3064) | 22.63% ± 1.14 | 5.42% ± 0.91 | 1.12% ± 0.34 |
| `silence_ratio` | Q2 (p25, p50] | [0.2164; 0.3289] (n=3063) | 30.04% ± 1.00 | 0.02% ± 0.04 | 0.08% ± 0.04 |
| `silence_ratio` | Q3 (p50, p75] | [0.3289; 0.4397] (n=3063) | 10.86% ± 1.97 | 0.00% ± 0.00 | 0.00% ± 0.00 |
| `silence_ratio` | Q4 > p75 | [0.4398; 0.849] (n=3063) | 1.18% ± 0.87 | 0.05% ± 0.05 | 0.08% ± 0.10 |

## Giới hạn

- Đây là phân tích hậu nghiệm sau khi đã thấy kết quả test (D032); không dùng để chọn mô hình hay đổi threshold.
- Đặc trưng audio chỉ tính trên tập dev (closed_dev_full_v1, 38.777 mẫu / 186 shard); tập test (closed_test_full_v1, 30.698 mẫu / 162 shard) chỉ dùng score đã lưu.
- Nhóm replay (~120 mẫu trên dev và test) chỉ mang tính mô tả (D032 mục 5), không dùng để rút kết luận.
- Tương quan giữa đặc trưng audio (độ dài, khoảng lặng, nền nhiễu) và tỷ lệ lỗi không chứng minh quan hệ nhân quả (D031).
- Kết quả chỉ áp dụng cho snapshot VSASV-HF-public-snapshot-v1 trong giao thức closed_train/dev/test speaker-disjoint; không tuyên bố tái lập official VSASV.
