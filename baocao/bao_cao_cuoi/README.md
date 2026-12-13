# Bản thảo báo cáo đồ án tốt nghiệp (nguồn Markdown)

Tên đề tài (chốt 03/12/2026, theo báo cáo tiến độ v5): **NGHIÊN CỨU PHÁT HIỆN TIẾNG NÓI GIẢ MẠO TIẾNG VIỆT DỰA TRÊN MÔ HÌNH XLS-R VÀ KỸ THUẬT TINH CHỈNH TỪNG PHẦN**. Hạn nộp: 03/01/2027.

Cách soạn (người dùng chọn 04/12/2026): viết từng chương bằng Markdown trong thư mục này, cuối cùng dựng một tệp `.docx` theo mẫu `baocao/Huong-dan-trinh-bay-DATN-26-2-2020.docx`.

## Tệp và trạng thái

| Tệp | Nội dung | Trạng thái |
|---|---|---|
| `00_phan_dau.md` | Bìa, lời cam đoan, lời cảm ơn, tóm tắt, danh mục viết tắt | Bản nháp 1 (tóm tắt xong 06/12); đã điền ngành, lời cảm ơn mẫu (13/12); mã số TLA126 |
| `01_gioi_thieu.md` | Chương 1 Giới thiệu | Bản nháp 1 (04/12) |
| `02_co_so_ly_thuyet.md` | Chương 2 Cơ sở lý thuyết | Bản nháp 1 (06/12) |
| `03_du_lieu_giao_thuc.md` | Chương 3 Dữ liệu và giao thức thực nghiệm | Bản nháp 1 (06/12) |
| `04_phuong_phap.md` | Chương 4 Phương pháp và cài đặt hệ thống | Bản nháp 1 (06/12) |
| `05_ket_qua.md` | Chương 5 Kết quả và phân tích | Bản nháp 1 (06/12); mục 5.10 OOD-01 viết 13/12 từ reports/ood_probe_v1 |
| `06_chuong_trinh_minh_hoa.md` | Chương 6 Chương trình minh họa | Bản nháp 1 (06/12); thiếu Hình 6.1 (sơ đồ) và ảnh chụp 6.2, 6.3 |
| `07_ket_luan.md` | Kết luận và hướng phát triển | Bản nháp 1 (06/12); đã cập nhật kết quả OOD-01 (13/12) |
| `90_tai_lieu_tham_khao.md` | Danh sách tài liệu tham khảo (khóa trích dẫn) | Bản nháp |
| `95_phu_luc.md` | Phụ lục 1–5 (36 lượt test, sổ đăng ký, D001–D039, cấu trúc mã, chạy lại) | Bản nháp 1 (06/12); bảng PL1–PL3 sinh bằng script, cần sinh lại nếu reports/decisions đổi |

## Quy ước viết

- `#` = tên chương (Heading 1, TNR 14, in hoa); `##` = tiểu mục x.y (Heading 2); `###` = x.y.z (Heading 3); tối đa 4 cấp. Số mục ghi tay trong tiêu đề.
- Nội dung (style Content): TNR 13, giãn dòng 1,5, căn đều hai bên. Lề trên/dưới 2,5 cm, trái 3 cm, phải 2 cm.
- Trích dẫn: `[@khoa]`, khóa định nghĩa trong `90_tai_lieu_tham_khao.md`; khi dựng `.docx` đánh số IEEE theo thứ tự xuất hiện.
- Bảng: dòng `Bảng x.y Tên bảng` đứng **trên** bảng. Hình: `![Hình x.y Tên hình](đường_dẫn)`, chú thích **dưới** hình. x là số chương.
- Phương trình: khối `$$ ... $$`, đánh số `(x-y)` ở lề phải khi dựng.
- Mỗi con số phải có nguồn trong `reports/` hoặc log; ghi nguồn bằng chú thích ẩn `<!-- nguồn: reports/... -->` ngay sau đoạn (bị bỏ khi dựng `.docx`).
- Số thập phân dùng dấu phẩy (8,14%); EER ghi 2 chữ số thập phân trong văn bản, bảng có thể ghi 4. "điểm %" cho hiệu hai EER.
- Không dùng số liệu trên test để chọn mô hình; mọi câu về test-full phải nói rõ threshold lấy từ dev-full.
- Không tuyên bố tái lập giao thức chính thức VSASV hay "unseen TTS engines" (D003).
