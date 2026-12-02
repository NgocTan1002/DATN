# SC-02 (X1A / D038) — Kiểm X1A và điều kiện giữ riêng noise_floor_30 trên dev

- **Trạng thái:** complete; cập nhật UTC: 2026-12-02T13:57:13.722863+00:00
- **Dữ liệu:** 2,000 mẫu (1,000 bonafide + 1,000 VC) trên 148 shard từ tập con T19b (`8a753aef4e10cbd197671134250c8f697f51d29ce7364c0da95659c9f8878073`)
- **Nguyên tắc:** biến đổi trên waveform gốc đầy đủ sau peak, trước crop/pad 4 giây; không đọc test, không dùng làm tiêu chí chọn mô hình.

## Kiểm tái tạo trên 200 mẫu đầu (100 bonafide + 100 VC)

| Mô hình | Tiêu chí | Đạt | Chi tiết |
|---|---|---|---|
| X1-L8-lr3e-5-aug-seed2026 | D034 | đạt | max |Δlogit|=0.00236, gap=0.00313, flips_out=0, score lưu = 1.0: 0/200, gap > 0,05: 0/200 |
| X1-L8-lr3e-5-seed2026 | D034 | đạt | max |Δlogit|=0.03785, gap=0.04256, flips_out=0, score lưu = 1.0: 0/200, gap > 0,05: 0/200 |

## Kết quả theo mô hình × điều kiện

| Mô hình | Điều kiện | EER % | Miss VC % | FPR % | Tỷ số EER | Δ EER (đ%) | Δ Miss VC (đ%) | Δ FPR (đ%) | Đổi QĐ | Chỉ báo | Thời gian (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| X1-L8-lr3e-5-aug-seed2026 | original (lưu) | 1.9000 | 2.0000 | 1.6000 | 1.000 | +0.0000 | +0.0000 | +0.0000 | 0 | — | 0.00 |
| X1-L8-lr3e-5-aug-seed2026 | trim_edges | 2.6000 | 2.8000 | 1.7000 | 1.368 | +0.7000 | +0.8000 | +0.1000 | 15 | yếu | 2636.26 |
| X1-L8-lr3e-5-aug-seed2026 | noise_floor | 2.5000 | 1.7000 | 4.7000 | 1.316 | +0.6000 | -0.3000 | +3.1000 | 36 | yếu, độ bền kém | 2646.72 |
| X1-L8-lr3e-5-aug-seed2026 | noise_floor_30 | 3.1000 | 0.4000 | 28.0000 | 1.632 | +1.2000 | -1.6000 | +26.4000 | 280 | trung bình, độ bền kém | 3542.30 |
| X1-L8-lr3e-5-seed2026 | original (lưu) | 1.2000 | 1.1000 | 1.2000 | 1.000 | +0.0000 | +0.0000 | +0.0000 | 0 | — | 0.00 |
| X1-L8-lr3e-5-seed2026 | noise_floor_30 | 3.3750 | 0.0000 | 47.1000 | 2.812 | +2.1750 | -1.1000 | +45.9000 | 470 | trung bình, độ bền kém | 3032.65 |

## Mức tổng theo mô hình và chi tiết trim_edges

| Mô hình | Mức tổng | Số mẫu bị cắt (BF / VC) | Giữ nguyên (fallback) | Trung vị bị cắt BF / VC (s, toàn lớp) |
|---|---|---|---:|---|
| X1-L8-lr3e-5-aug-seed2026 | **yếu** | 144 / 922 | 0 | 0.000 / 1.470 |

## Tiêu chí đăng ký trước D038 (mục 4)

| Tiêu chí | Giá trị X1A | Mốc đối chiếu | Kết quả |
|---|---|---|---|
| (i) EER dev-full (38.777 mẫu) | 1.469861% | ≤ 1.116211% | không đạt |
| (ii) Mức tổng SC-02 (`trim_edges`, `noise_floor`) | **yếu** | < **trung bình** (X1 ×1, `shortcut_probe_sc02.json`) | đạt |
| (iii) Điều kiện giữ riêng `noise_floor_30` (−30 dB) | **trung bình** | ≤ **trung bình** (X1 ×1 seed 2026) | đạt |

- **Tổng hợp cả ba tiêu chí (`all_passed`):** **không đạt**.

## Giới hạn

- Chỉ kiểm tra 1 seed huấn luyện (2026) của X1A (X1-L8-lr3e-5-aug), nên không ước lượng được dao động giữa các seed.
- Tăng cường khi train của X1A dùng cùng họ biến đổi với SC-02 (trim_edges và nhiễu trắng Gauss), nên trim_edges và noise_floor chủ yếu đo độ bất biến với chính các biến đổi đó, không phải phép thử độc lập.
- Điều kiện noise_floor_30 (−30 dB, mạnh hơn vùng train [40, 60] dB) chỉ giữ riêng một phần vì vẫn là nhiễu trắng.
- D038 là thí nghiệm khám phá hậu nghiệm sau khi đã mở cổng và xem kết quả test-full (01/12/2026); X1A không đăng ký registry và không chấm test.
- Chỉ đánh giá 2.000 mẫu (1.000 bonafide + 1.000 VC) thuộc tập con T19b trên closed_dev (riêng EER tiêu chí (i) lấy trên đủ 38.777 mẫu closed_dev_full_v1); kết quả chỉ áp dụng cho VSASV-HF-public-snapshot-v1.
