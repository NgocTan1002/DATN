# Báo cáo phép thử định tính ngoài phân bố (OOD-01, D039)

## 1. Nhận dạng phép thử và dữ liệu

- Thời gian tạo (UTC): `2026-12-12T09:52:37.048655+00:00`
- Commit nền: `e12b6e4cbd517cf9a4b3e5801b3918d07f274593`
- Thư mục dữ liệu: `data/raw/ood_probe_v1`
- Tệp metadata: `data/raw/ood_probe_v1/metadata.csv` (SHA-256: `d1398f1c34d6b3a77214ed422d2aea96e1040e486cdd6954c0163f6931ec1ba5`)
- Cấu hình âm thanh: `configs/audio.json` (SHA-256: `0f6c788894da54085b4e9d48bffb2b35e55afb3c0588c6fb9803fe6679bbbee5`)
- Tổng số tệp trong metadata: **90** (đã chấm: **90**, loại do lỗi giải mã: **0**)

### Mô hình và threshold (khóa từ dev-full của chính mô hình)

| model_id | family | dev_eer | decision_threshold | threshold_source | checkpoint_sha256 |
|---|---|---:|---:|---|---|
| `scale2-X1-L8-lr3e-5-seed2027` | X1-scale2 | 0.24% | `0.0578256079418` | development_eer (registry) | `a9ed12b3cdb3805f46836cb2a371e07014fdab835704eacf6956edecb31c4e6f` |
| `X1-L8-lr3e-5-seed2026` | X1 | 0.82% | `0.000157672145366` | development_eer (registry) | `d4a60373a88e0e72192d6040441d6adee8928eddb3a8a6129ccf5ac18dc5da50` |
| `X1-L8-lr3e-5-aug-seed2026` | X1A | 1.47% | `0.095830464253` | development_eer | `2e0a8a0d736c549f365009e625fc3ef6a34da7235b8365986133efc68e6b6a91` |

## 2. Tệp bị loại do không giải mã được

Không có tệp nào bị loại; toàn bộ tệp trong metadata đều được chấm.

## 3. Tổng hợp kết quả theo mô hình

### Mô hình `scale2-X1-L8-lr3e-5-seed2027`

- Tổng quan: **71/90** đúng (78.89%, CI Wilson 95%: [69.37%, 86.05%]); FPR bonafide: 12.50% (5/40); Miss spoof: 28.00% (14/50).

#### Theo nhóm (group)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `A` | 30 | 26 | 86.67% | [70.32%, 94.69%] | 13.33% (4/30) | — | 0.0000 / 0.0000 / 1.0000 |
| `B` | 40 | 35 | 87.50% | [73.89%, 94.54%] | — | 12.50% (5/40) | 0.0000 / 0.9998 / 1.0000 |
| `C` | 10 | 1 | 10.00% | [1.79%, 40.42%] | — | 90.00% (9/10) | 0.0000 / 0.0000 / 0.9973 |
| `D` | 10 | 9 | 90.00% | [59.58%, 98.21%] | 10.00% (1/10) | — | 0.0000 / 0.0001 / 1.0000 |

#### Theo công cụ (engine)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `edge_tts_7.4.2` | 20 | 17 | 85.00% | [63.96%, 94.76%] | — | 15.00% (3/20) | 0.0000 / 0.9998 / 1.0000 |
| `human` | 40 | 35 | 87.50% | [73.89%, 94.54%] | 12.50% (5/40) | — | 0.0000 / 0.0000 / 1.0000 |
| `mms_tts_vits` | 10 | 8 | 80.00% | [49.02%, 94.33%] | — | 20.00% (2/10) | 0.0000 / 0.6905 / 0.9999 |
| `replay` | 10 | 1 | 10.00% | [1.79%, 40.42%] | — | 90.00% (9/10) | 0.0000 / 0.0000 / 0.9973 |
| `windows_sapi` | 10 | 10 | 100.00% | [72.25%, 100.00%] | — | 0.00% (0/10) | 0.7934 / 1.0000 / 1.0000 |

#### Theo thiết bị (device)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `iphone_voicememos` | 30 | 27 | 90.00% | [74.38%, 96.54%] | 10.00% (3/30) | — | 0.0000 / 0.0000 / 1.0000 |
| `laptop_mic` | 10 | 8 | 80.00% | [49.02%, 94.33%] | 20.00% (2/10) | — | 0.0000 / 0.0000 / 0.8135 |
| `laptop_speaker_to_iphone_voicememos` | 10 | 1 | 10.00% | [1.79%, 40.42%] | — | 90.00% (9/10) | 0.0000 / 0.0000 / 0.9973 |
| `none` | 40 | 35 | 87.50% | [73.89%, 94.54%] | — | 12.50% (5/40) | 0.0000 / 0.9998 / 1.0000 |

#### Theo điều kiện (condition)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `A1_quiet` | 10 | 9 | 90.00% | [59.58%, 98.21%] | 10.00% (1/10) | — | 0.0000 / 0.0001 / 1.0000 |
| `A2_laptop` | 10 | 8 | 80.00% | [49.02%, 94.33%] | 20.00% (2/10) | — | 0.0000 / 0.0000 / 0.8135 |
| `A3_noisy` | 10 | 9 | 90.00% | [59.58%, 98.21%] | 10.00% (1/10) | — | 0.0000 / 0.0000 / 0.2622 |
| `mp3_128k` | 10 | 9 | 90.00% | [59.58%, 98.21%] | 10.00% (1/10) | — | 0.0000 / 0.0001 / 1.0000 |
| `replay` | 10 | 1 | 10.00% | [1.79%, 40.42%] | — | 90.00% (9/10) | 0.0000 / 0.0000 / 0.9973 |
| `tts_clean` | 40 | 35 | 87.50% | [73.89%, 94.54%] | — | 12.50% (5/40) | 0.0000 / 0.9998 / 1.0000 |

#### So sánh đặc trưng âm thanh giữa tệp đúng và sai

| Đặc trưng | Tập | n | Min | Trung vị | Trung bình | Max |
|---|---|---:|---:|---:|---:|---:|
| edge_silence_s (giây) | Đúng | 71 | 0.0300 | 0.6730 | 0.5739 | 1.5643 |
| edge_silence_s (giây) | Sai | 19 | 0.0400 | 0.0800 | 0.3906 | 1.5443 |
| noise_floor_db (dB) | Đúng | 71 | -114.5234 | -61.5938 | -66.0776 | -10.1787 |
| noise_floor_db (dB) | Sai | 19 | -111.9609 | -33.7048 | -49.1732 | -15.5777 |

#### Danh sách mọi tệp chấm sai (19 tệp)

| Tệp | Nhóm | Kỳ vọng | Dự đoán | Score | Threshold | Công cụ | Thiết bị | Điều kiện | edge_silence_s | noise_floor_db |
|---|---|---|---|---:|---:|---|---|---|---:|---:|
| `A/A1_S1_s09.wav` | A | bonafide | spoof (Giả mạo) | 0.999981 | 0.0578256 | human | iphone_voicememos | A1_quiet | 0.0800 | -31.08 |
| `A/A2_02.wav` | A | bonafide | spoof (Giả mạo) | 0.131306 | 0.0578256 | human | laptop_mic | A2_laptop | 1.5443 | -60.32 |
| `A/A2_10.wav` | A | bonafide | spoof (Giả mạo) | 0.813511 | 0.0578256 | human | laptop_mic | A2_laptop | 0.5050 | -56.71 |
| `A/A3_S1_s02.wav` | A | bonafide | spoof (Giả mạo) | 0.262184 | 0.0578256 | human | iphone_voicememos | A3_noisy | 0.0400 | -15.58 |
| `B/B_edge-namminh_s04.mp3` | B | spoof | bonafide (Thật) | 0.025578 | 0.0578256 | edge_tts_7.4.2 | none | tts_clean | 1.0170 | -111.96 |
| `B/B_edge-namminh_s05.mp3` | B | spoof | bonafide (Thật) | 0.001090 | 0.0578256 | edge_tts_7.4.2 | none | tts_clean | 1.0790 | -111.26 |
| `B/B_edge-namminh_s10.mp3` | B | spoof | bonafide (Thật) | 0.000001 | 0.0578256 | edge_tts_7.4.2 | none | tts_clean | 1.0190 | -110.77 |
| `B/B_mms-vie_s08.wav` | B | spoof | bonafide (Thật) | 0.001592 | 0.0578256 | mms_tts_vits | none | tts_clean | 0.7990 | -64.08 |
| `B/B_mms-vie_s10.wav` | B | spoof | bonafide (Thật) | 0.000035 | 0.0578256 | mms_tts_vits | none | tts_clean | 0.6370 | -67.13 |
| `C/C_replay_S1_s01.wav` | C | spoof | bonafide (Thật) | 0.000000 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0800 | -34.00 |
| `C/C_replay_S1_s02.wav` | C | spoof | bonafide (Thật) | 0.000001 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.1210 | -38.47 |
| `C/C_replay_S1_s03.wav` | C | spoof | bonafide (Thật) | 0.000000 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0700 | -29.07 |
| `C/C_replay_S1_s04.wav` | C | spoof | bonafide (Thật) | 0.000005 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -28.53 |
| `C/C_replay_S1_s05.wav` | C | spoof | bonafide (Thật) | 0.000000 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0700 | -33.70 |
| `C/C_replay_S1_s06.wav` | C | spoof | bonafide (Thật) | 0.000000 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -24.46 |
| `C/C_replay_S1_s07.wav` | C | spoof | bonafide (Thật) | 0.000000 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0500 | -27.43 |
| `C/C_replay_S1_s08.wav` | C | spoof | bonafide (Thật) | 0.000000 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -27.20 |
| `C/C_replay_S1_s10.wav` | C | spoof | bonafide (Thật) | 0.000000 | 0.0578256 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0504 | -31.45 |
| `D/D_mp3-128k_S1_s09.mp3` | D | bonafide | spoof (Giả mạo) | 0.999980 | 0.0578256 | human | iphone_voicememos | mp3_128k | 0.0800 | -31.09 |

### Mô hình `X1-L8-lr3e-5-seed2026`

- Tổng quan: **69/90** đúng (76.67%, CI Wilson 95%: [66.95%, 84.20%]); FPR bonafide: 0.00% (0/40); Miss spoof: 42.00% (21/50).

#### Theo nhóm (group)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `A` | 30 | 30 | 100.00% | [88.65%, 100.00%] | 0.00% (0/30) | — | 0.0000 / 0.0000 / 0.0000 |
| `B` | 40 | 29 | 72.50% | [57.17%, 83.89%] | — | 27.50% (11/40) | 0.0000 / 0.8985 / 1.0000 |
| `C` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0000 / 0.0000 / 0.0000 |
| `D` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0000 / 0.0000 / 0.0000 |

#### Theo công cụ (engine)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `edge_tts_7.4.2` | 20 | 17 | 85.00% | [63.96%, 94.76%] | — | 15.00% (3/20) | 0.0000 / 0.8985 / 1.0000 |
| `human` | 40 | 40 | 100.00% | [91.24%, 100.00%] | 0.00% (0/40) | — | 0.0000 / 0.0000 / 0.0000 |
| `mms_tts_vits` | 10 | 2 | 20.00% | [5.67%, 50.98%] | — | 80.00% (8/10) | 0.0000 / 0.0000 / 0.1450 |
| `replay` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0000 / 0.0000 / 0.0000 |
| `windows_sapi` | 10 | 10 | 100.00% | [72.25%, 100.00%] | — | 0.00% (0/10) | 1.0000 / 1.0000 / 1.0000 |

#### Theo thiết bị (device)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `iphone_voicememos` | 30 | 30 | 100.00% | [88.65%, 100.00%] | 0.00% (0/30) | — | 0.0000 / 0.0000 / 0.0000 |
| `laptop_mic` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0000 / 0.0000 / 0.0000 |
| `laptop_speaker_to_iphone_voicememos` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0000 / 0.0000 / 0.0000 |
| `none` | 40 | 29 | 72.50% | [57.17%, 83.89%] | — | 27.50% (11/40) | 0.0000 / 0.8985 / 1.0000 |

#### Theo điều kiện (condition)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `A1_quiet` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0000 / 0.0000 / 0.0000 |
| `A2_laptop` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0000 / 0.0000 / 0.0000 |
| `A3_noisy` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0000 / 0.0000 / 0.0000 |
| `mp3_128k` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0000 / 0.0000 / 0.0000 |
| `replay` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0000 / 0.0000 / 0.0000 |
| `tts_clean` | 40 | 29 | 72.50% | [57.17%, 83.89%] | — | 27.50% (11/40) | 0.0000 / 0.8985 / 1.0000 |

#### So sánh đặc trưng âm thanh giữa tệp đúng và sai

| Đặc trưng | Tập | n | Min | Trung vị | Trung bình | Max |
|---|---|---:|---:|---:|---:|---:|
| edge_silence_s (giây) | Đúng | 69 | 0.0300 | 0.7443 | 0.5673 | 1.5643 |
| edge_silence_s (giây) | Sai | 21 | 0.0500 | 0.4050 | 0.4297 | 1.1610 |
| noise_floor_db (dB) | Đúng | 69 | -114.5234 | -59.2702 | -65.0363 | -10.1787 |
| noise_floor_db (dB) | Sai | 21 | -112.3845 | -46.4140 | -54.2045 | -24.4619 |

#### Danh sách mọi tệp chấm sai (21 tệp)

| Tệp | Nhóm | Kỳ vọng | Dự đoán | Score | Threshold | Công cụ | Thiết bị | Điều kiện | edge_silence_s | noise_floor_db |
|---|---|---|---|---:|---:|---|---|---|---:|---:|
| `B/B_edge-namminh_s04.mp3` | B | spoof | bonafide (Thật) | 0.000103 | 0.000157672 | edge_tts_7.4.2 | none | tts_clean | 1.0170 | -111.96 |
| `B/B_edge-namminh_s07.mp3` | B | spoof | bonafide (Thật) | 0.000073 | 0.000157672 | edge_tts_7.4.2 | none | tts_clean | 1.1610 | -112.38 |
| `B/B_edge-namminh_s10.mp3` | B | spoof | bonafide (Thật) | 0.000004 | 0.000157672 | edge_tts_7.4.2 | none | tts_clean | 1.0190 | -110.77 |
| `B/B_mms-vie_s01.wav` | B | spoof | bonafide (Thật) | 0.000002 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.6590 | -64.25 |
| `B/B_mms-vie_s02.wav` | B | spoof | bonafide (Thật) | 0.000001 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.4050 | -46.41 |
| `B/B_mms-vie_s03.wav` | B | spoof | bonafide (Thật) | 0.000036 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.7410 | -69.77 |
| `B/B_mms-vie_s05.wav` | B | spoof | bonafide (Thật) | 0.000022 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.6730 | -65.75 |
| `B/B_mms-vie_s06.wav` | B | spoof | bonafide (Thật) | 0.000028 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.6690 | -58.38 |
| `B/B_mms-vie_s07.wav` | B | spoof | bonafide (Thật) | 0.000006 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.5630 | -63.29 |
| `B/B_mms-vie_s08.wav` | B | spoof | bonafide (Thật) | 0.000021 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.7990 | -64.08 |
| `B/B_mms-vie_s10.wav` | B | spoof | bonafide (Thật) | 0.000007 | 0.000157672 | mms_tts_vits | none | tts_clean | 0.6370 | -67.13 |
| `C/C_replay_S1_s01.wav` | C | spoof | bonafide (Thật) | 0.000001 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0800 | -34.00 |
| `C/C_replay_S1_s02.wav` | C | spoof | bonafide (Thật) | 0.000001 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.1210 | -38.47 |
| `C/C_replay_S1_s03.wav` | C | spoof | bonafide (Thật) | 0.000001 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0700 | -29.07 |
| `C/C_replay_S1_s04.wav` | C | spoof | bonafide (Thật) | 0.000003 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -28.53 |
| `C/C_replay_S1_s05.wav` | C | spoof | bonafide (Thật) | 0.000002 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0700 | -33.70 |
| `C/C_replay_S1_s06.wav` | C | spoof | bonafide (Thật) | 0.000001 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -24.46 |
| `C/C_replay_S1_s07.wav` | C | spoof | bonafide (Thật) | 0.000001 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0500 | -27.43 |
| `C/C_replay_S1_s08.wav` | C | spoof | bonafide (Thật) | 0.000004 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -27.20 |
| `C/C_replay_S1_s09.wav` | C | spoof | bonafide (Thật) | 0.000002 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -29.81 |
| `C/C_replay_S1_s10.wav` | C | spoof | bonafide (Thật) | 0.000001 | 0.000157672 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0504 | -31.45 |

### Mô hình `X1-L8-lr3e-5-aug-seed2026`

- Tổng quan: **72/90** đúng (80.00%, CI Wilson 95%: [70.59%, 86.96%]); FPR bonafide: 5.00% (2/40); Miss spoof: 32.00% (16/50).

#### Theo nhóm (group)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `A` | 30 | 29 | 96.67% | [83.33%, 99.41%] | 3.33% (1/30) | — | 0.0005 / 0.0095 / 0.1085 |
| `B` | 40 | 34 | 85.00% | [70.93%, 92.94%] | — | 15.00% (6/40) | 0.0054 / 0.8555 / 0.9999 |
| `C` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0004 / 0.0073 / 0.0916 |
| `D` | 10 | 9 | 90.00% | [59.58%, 98.21%] | 10.00% (1/10) | — | 0.0006 / 0.0190 / 0.1275 |

#### Theo công cụ (engine)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `edge_tts_7.4.2` | 20 | 18 | 90.00% | [69.90%, 97.21%] | — | 10.00% (2/20) | 0.0139 / 0.8555 / 0.9997 |
| `human` | 40 | 38 | 95.00% | [83.50%, 98.62%] | 5.00% (2/40) | — | 0.0005 / 0.0097 / 0.1275 |
| `mms_tts_vits` | 10 | 6 | 60.00% | [31.27%, 83.18%] | — | 40.00% (4/10) | 0.0054 / 0.1280 / 0.7427 |
| `replay` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0004 / 0.0073 / 0.0916 |
| `windows_sapi` | 10 | 10 | 100.00% | [72.25%, 100.00%] | — | 0.00% (0/10) | 0.9991 / 0.9999 / 0.9999 |

#### Theo thiết bị (device)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `iphone_voicememos` | 30 | 28 | 93.33% | [78.68%, 98.15%] | 6.67% (2/30) | — | 0.0005 / 0.0087 / 0.1275 |
| `laptop_mic` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0030 / 0.0480 / 0.0797 |
| `laptop_speaker_to_iphone_voicememos` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0004 / 0.0073 / 0.0916 |
| `none` | 40 | 34 | 85.00% | [70.93%, 92.94%] | — | 15.00% (6/40) | 0.0054 / 0.8555 / 0.9999 |

#### Theo điều kiện (condition)

| Giá trị | n | Đúng | Tỷ lệ đúng | CI Wilson 95% | FPR (bonafide) | Miss (spoof) | Score (min / trung vị / max) |
|---|---:|---:|---:|---|---:|---:|---|
| `A1_quiet` | 10 | 9 | 90.00% | [59.58%, 98.21%] | 10.00% (1/10) | — | 0.0006 / 0.0177 / 0.1085 |
| `A2_laptop` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0030 / 0.0480 / 0.0797 |
| `A3_noisy` | 10 | 10 | 100.00% | [72.25%, 100.00%] | 0.00% (0/10) | — | 0.0005 / 0.0008 / 0.0040 |
| `mp3_128k` | 10 | 9 | 90.00% | [59.58%, 98.21%] | 10.00% (1/10) | — | 0.0006 / 0.0190 / 0.1275 |
| `replay` | 10 | 0 | 0.00% | [0.00%, 27.75%] | — | 100.00% (10/10) | 0.0004 / 0.0073 / 0.0916 |
| `tts_clean` | 40 | 34 | 85.00% | [70.93%, 92.94%] | — | 15.00% (6/40) | 0.0054 / 0.8555 / 0.9999 |

#### So sánh đặc trưng âm thanh giữa tệp đúng và sai

| Đặc trưng | Tập | n | Min | Trung vị | Trung bình | Max |
|---|---|---:|---:|---:|---:|---:|
| edge_silence_s (giây) | Đúng | 72 | 0.0300 | 0.7527 | 0.5979 | 1.5643 |
| edge_silence_s (giây) | Sai | 18 | 0.0500 | 0.0700 | 0.2845 | 1.0190 |
| noise_floor_db (dB) | Đúng | 72 | -114.5234 | -60.9995 | -66.6423 | -10.1787 |
| noise_floor_db (dB) | Sai | 18 | -111.9609 | -32.5795 | -45.9754 | -24.4619 |

#### Danh sách mọi tệp chấm sai (18 tệp)

| Tệp | Nhóm | Kỳ vọng | Dự đoán | Score | Threshold | Công cụ | Thiết bị | Điều kiện | edge_silence_s | noise_floor_db |
|---|---|---|---|---:|---:|---|---|---|---:|---:|
| `A/A1_S1_s08.wav` | A | bonafide | spoof (Giả mạo) | 0.108510 | 0.0958305 | human | iphone_voicememos | A1_quiet | 0.0700 | -29.80 |
| `B/B_edge-namminh_s04.mp3` | B | spoof | bonafide (Thật) | 0.056587 | 0.0958305 | edge_tts_7.4.2 | none | tts_clean | 1.0170 | -111.96 |
| `B/B_edge-namminh_s10.mp3` | B | spoof | bonafide (Thật) | 0.013897 | 0.0958305 | edge_tts_7.4.2 | none | tts_clean | 1.0190 | -110.77 |
| `B/B_mms-vie_s01.wav` | B | spoof | bonafide (Thật) | 0.061475 | 0.0958305 | mms_tts_vits | none | tts_clean | 0.6590 | -64.25 |
| `B/B_mms-vie_s02.wav` | B | spoof | bonafide (Thật) | 0.005426 | 0.0958305 | mms_tts_vits | none | tts_clean | 0.4050 | -46.41 |
| `B/B_mms-vie_s07.wav` | B | spoof | bonafide (Thật) | 0.067924 | 0.0958305 | mms_tts_vits | none | tts_clean | 0.5630 | -63.29 |
| `B/B_mms-vie_s10.wav` | B | spoof | bonafide (Thật) | 0.017320 | 0.0958305 | mms_tts_vits | none | tts_clean | 0.6370 | -67.13 |
| `C/C_replay_S1_s01.wav` | C | spoof | bonafide (Thật) | 0.066156 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0800 | -34.00 |
| `C/C_replay_S1_s02.wav` | C | spoof | bonafide (Thật) | 0.091623 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.1210 | -38.47 |
| `C/C_replay_S1_s03.wav` | C | spoof | bonafide (Thật) | 0.005734 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0700 | -29.07 |
| `C/C_replay_S1_s04.wav` | C | spoof | bonafide (Thật) | 0.014220 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -28.53 |
| `C/C_replay_S1_s05.wav` | C | spoof | bonafide (Thật) | 0.008803 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0700 | -33.70 |
| `C/C_replay_S1_s06.wav` | C | spoof | bonafide (Thật) | 0.002547 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -24.46 |
| `C/C_replay_S1_s07.wav` | C | spoof | bonafide (Thật) | 0.001156 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0500 | -27.43 |
| `C/C_replay_S1_s08.wav` | C | spoof | bonafide (Thật) | 0.031167 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -27.20 |
| `C/C_replay_S1_s09.wav` | C | spoof | bonafide (Thật) | 0.005634 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0600 | -29.81 |
| `C/C_replay_S1_s10.wav` | C | spoof | bonafide (Thật) | 0.000375 | 0.0958305 | replay | laptop_speaker_to_iphone_voicememos | replay | 0.0504 | -31.45 |
| `D/D_mp3-128k_S1_s08.mp3` | D | bonafide | spoof (Giả mạo) | 0.127504 | 0.0958305 | human | iphone_voicememos | mp3_128k | 0.0700 | -29.81 |

## Diễn giải và giới hạn

- **Diễn giải (D039 mục 5):** kết quả chỉ là minh họa định tính hậu nghiệm, **không phải EER**, **không thay kết quả chính** của D032, D035, D036, và **không dùng để chọn mô hình**. Không suy rộng thành tuyên bố phát hiện được TTS nói chung.
- **Giới hạn (D039):** mẫu nhỏ, ít người nói, không đại diện; công cụ TTS chọn theo khả năng tiếp cận; điều kiện thu không kiểm soát chặt.
