# SC-02 (scale2) — Kiểm X1 ×2 dựa vào khoảng lặng và nền nhiễu trên dev

- **Trạng thái:** complete; cập nhật UTC: 2026-12-02T01:56:31.853058+00:00
- **Dữ liệu:** 2,000 mẫu (1,000 bonafide + 1,000 VC) trên 148 shard từ tập con T19b (`8a753aef4e10cbd197671134250c8f697f51d29ce7364c0da95659c9f8878073`)
- **Nguyên tắc:** biến đổi trên waveform gốc đầy đủ sau peak, trước crop/pad 4 giây; không đọc test, không dùng làm tiêu chí chọn mô hình.

## Kiểm tái tạo trên 200 mẫu đầu (100 bonafide + 100 VC)

| Mô hình | Tiêu chí | Đạt | Chi tiết |
|---|---|---|---|
| scale2-X1-L8-lr3e-5-seed2026 | D034 | đạt | max |Δlogit|=20.04741, gap=20.10127, flips_out=0, score lưu = 1.0: 78/200, gap > 0,05: 91/200 |

Ở mẫu có score lưu bão hòa (1.0 dạng float32), dung sai D034 = 0,05 + gap lớn nên phép tái tạo không kiểm chặt; kết luận đổi quyết định vẫn hợp lệ vì 0 mẫu đổi quyết định.

## Kết quả theo mô hình × điều kiện

| Mô hình | Điều kiện | EER % | Miss VC % | FPR % | Tỷ số EER | Δ EER (đ%) | Δ Miss VC (đ%) | Δ FPR (đ%) | Đổi QĐ | Chỉ báo | Thời gian (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| scale2-X1-L8-lr3e-5-seed2026 | original (lưu) | 0.3000 | 0.0000 | 0.3000 | 1.000 | +0.0000 | +0.0000 | +0.0000 | 0 | — | 0.00 |
| scale2-X1-L8-lr3e-5-seed2026 | trim_edges | 1.2000 | 4.0000 | 0.1000 | 4.000 | +0.9000 | +4.0000 | -0.2000 | 42 | trung bình | 2736.24 |
| scale2-X1-L8-lr3e-5-seed2026 | noise_floor | 3.0000 | 9.0000 | 0.8000 | 10.000 | +2.7000 | +9.0000 | +0.5000 | 99 | mạnh | 2328.13 |

## Mức tổng theo mô hình và chi tiết trim_edges

| Mô hình | Mức tổng | Số mẫu bị cắt (BF / VC) | Giữ nguyên (fallback) | Trung vị bị cắt BF / VC (s, toàn lớp) |
|---|---|---|---:|---|
| scale2-X1-L8-lr3e-5-seed2026 | **mạnh** | 144 / 922 | 0 | 0.000 / 1.470 |

## Đối chiếu với X1 ×1 (seed 2026, reports/shortcut_probe_sc02.json)

| Mô hình (quy mô) | Điều kiện | EER % | Miss VC % | FPR % | Tỷ số EER | Δ EER (đ%) | Δ Miss VC (đ%) | Δ FPR (đ%) | Chỉ báo | Mức tổng |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| X1-L8-lr3e-5-seed2026 (×1) | original (lưu) | 1.2000 | 1.1000 | 1.2000 | 1.000 | +0.0000 | +0.0000 | +0.0000 | — | **trung bình** |
| X1-L8-lr3e-5-seed2026 (×1) | trim_edges | 1.4000 | 2.3000 | 1.2000 | 1.167 | +0.2000 | +1.2000 | +0.0000 | yếu | **trung bình** |
| X1-L8-lr3e-5-seed2026 (×1) | noise_floor | 2.5000 | 1.5000 | 5.6000 | 2.083 | +1.3000 | +0.4000 | +4.4000 | trung bình, độ bền kém | **trung bình** |
| scale2-X1-L8-lr3e-5-seed2026 (×2) | original (lưu) | 0.3000 | 0.0000 | 0.3000 | 1.000 | +0.0000 | +0.0000 | +0.0000 | — | **mạnh** |
| scale2-X1-L8-lr3e-5-seed2026 (×2) | trim_edges | 1.2000 | 4.0000 | 0.1000 | 4.000 | +0.9000 | +4.0000 | -0.2000 | trung bình | **mạnh** |
| scale2-X1-L8-lr3e-5-seed2026 (×2) | noise_floor | 3.0000 | 9.0000 | 0.8000 | 10.000 | +2.7000 | +9.0000 | +0.5000 | mạnh | **mạnh** |

## Giới hạn

- Chỉ kiểm tra seed huấn luyện 2026 của mô hình X1 ×2 (scale2-X1-L8-lr3e-5-seed2026).
- Phép kiểm bổ sung thực hiện sau khi đã mở cổng test (01/12/2026), chỉ đánh giá 2.000 mẫu (1.000 bonafide + 1.000 VC) thuộc tập con T19b trên closed_dev; không đọc test.
- Cắt khoảng lặng (trim_edges) và cộng nhiễu (noise_floor) cũng làm thay đổi nội dung hợp lệ hoặc biên phân đoạn 4 giây, nên EER tăng không thuần túy do lối tắt.
- noise_floor đồng thời là phép thử độ bền trước nhiễu cộng.
- Kết quả chỉ áp dụng cho VSASV-HF-public-snapshot-v1 và tập huấn luyện ×2 gồm 31.770 mẫu closed_train.
