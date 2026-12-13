# Hướng dẫn dựng báo cáo ĐATN (.docx) từ bản thảo Markdown

Tài liệu này hướng dẫn cách cài đặt phụ thuộc, sinh lại bảng Phụ lục 1–3, dựng tệp báo cáo `.docx` theo mẫu trình bày của Trường Đại học Thủy lợi, và cập nhật trường tự động trong Microsoft Word.

## 1. Cài đặt phụ thuộc

Tất cả phụ thuộc được cài cục bộ trong `.venv` (không cần cài `pandoc` toàn hệ thống vì `pypandoc_binary` đã đóng gói sẵn `pandoc` 3.9):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-report.txt
```

Kiểm tra nhanh phiên bản `pandoc` tích hợp:

```powershell
.venv\Scripts\python.exe -c "import pypandoc; print(pypandoc.get_pandoc_version())"
```

## 2. Sinh lại bảng Phụ lục 1–3 (khi số liệu hoặc quyết định thay đổi)

Các bảng PL1.1, PL2.1 và PL3.1 trong `baocao/bao_cao_cuoi/95_phu_luc.md` được sinh trực tiếp từ `reports/test_results_v1.json`, `reports/model_registry_{v1,x1r,scale2}.json` (có kiểm khớp `checkpoint_sha256 == reported_checkpoint_sha256` cho cả 18 mục) và `docs/decisions.md`:

```powershell
$env:PYTHONUTF8='1'
.venv\Scripts\python.exe scripts\build_report_appendix.py --out .cache\report01\pl_regen.md
```

Nếu bỏ tham số `--out`, lệnh in trực tiếp ra stdout.

## 3. Dựng tệp báo cáo `.docx`

Chạy lệnh sau tại thư mục gốc kho mã nguồn:

```powershell
$env:PYTHONUTF8='1'
.venv\Scripts\python.exe scripts\build_report_docx.py `
  --src baocao\bao_cao_cuoi `
  --template baocao\Huong-dan-trinh-bay-DATN-26-2-2020.docx `
  --out baocao\bao_cao_cuoi\build\DATN_NguyenNgocTan.docx `
  --report reports\report_docx_build.json
```

Đầu ra:
- Tệp Word: `baocao/bao_cao_cuoi/build/DATN_NguyenNgocTan.docx` (đã loại khỏi Git trong `.gitignore`).
- Báo cáo kiểm kê bản dựng: `reports/report_docx_build.json` và `reports/report_docx_build.md`.

Quá trình dựng không sửa bất kỳ tệp `.md` nào trong `baocao/bao_cao_cuoi/` và không sửa tệp mẫu của trường; mọi biến đổi (bỏ chú thích `<!-- ... -->`, đánh số trích dẫn IEEE theo thứ tự xuất hiện, tạo tài liệu tham chiếu sạch thân, chuẩn hóa style) đều thực hiện trong bộ nhớ và thư mục tạm.

## 4. Cập nhật trường trong Microsoft Word

Tệp `.docx` đã bật cờ `w:updateFields` trong `settings.xml`. Khi mở bằng Microsoft Word:

1. Nếu Word hiện hộp thoại hỏi cập nhật các trường liên kết, chọn **Yes**.
2. Để chắc chắn mọi trường (Mục lục, Danh mục các hình ảnh, Danh mục bảng biểu, số trang) đều được tính lại đầy đủ:
   - Nhấn **Ctrl + A** để chọn toàn bộ tài liệu.
   - Nhấn **F9** (trên một số máy xách tay là **Fn + F9**).
   - Khi hộp thoại *Update Table of Contents* / *Update Table of Figures* hiện ra, chọn **Update entire table** rồi nhấn **OK**.
3. Kiểm tra trực quan các mục:
   - Bìa chính, bìa phụ và trang `[CHÈN BẢN QUÉT TỜ NHIỆM VỤ ĐỒ ÁN]` không đánh số trang.
   - Từ **LỜI CAM ĐOAN** đến hết **DANH MỤC CÁC TỪ VIẾT TẮT** đánh số La Mã thường (`i, ii, iii, ...`).
   - Từ **CHƯƠNG 1** trở đi đánh số Ả Rập bắt đầu từ `1`.
   - Các đoạn tô nền vàng (chỗ `[CẦN ĐIỀN`, `[NGƯỜI DÙNG VIẾT`, `[CHỜ DỮ LIỆU`, `(CẦN KIỂM)`) cần hoàn thiện và bỏ tô vàng trước khi in/nộp.

## 5. Chạy kiểm thử tự động

```powershell
$env:PYTHONUTF8='1'
.venv\Scripts\python.exe -m unittest tests.test_build_report_appendix tests.test_build_report_docx -v
```

## 6. Các giới hạn đã biết

- **Trường động cần Word cập nhật:** Mục lục (`TOC \o "3-3" \h \z \t "Heading 1,1,Heading 2,2,Heading 1N,1"`), Danh mục các hình ảnh (`TOC \c "Hình"`), Danh mục bảng biểu (`TOC \c "Bảng"`) và số trang cuối cùng chỉ hiển thị đầy đủ sau khi mở tệp trong Microsoft Word và cập nhật trường (`Ctrl+A` → `F9`). Các tiêu đề `LỜI CAM ĐOAN`, `LỜI CẢM ƠN`, `MỤC LỤC` dùng style `CoverB` (không đưa vào Mục lục) đúng theo mẫu trường.
- **Đánh số tiêu đề tự động:** Các tiêu đề Chương (`Heading 1`), tiểu mục cấp 2 (`Heading 2`) và cấp 3 (`Heading 3`) dùng Multilevel list sẵn có trong mẫu của trường; script gỡ phần số ghi tay trong Markdown và kiểm khớp số thứ tự với số Word tự sinh. Các tiêu đề `##` nằm dưới `Heading 1N` (trong Kết luận và Phụ lục) được tắt đánh số tự động (`numId=0`) để tránh Word đánh số nối tiếp Chương 6.
- **Chú thích hình và bảng:** Chú thích dùng style `Caption` kèm trường `SEQ Hình \* ARABIC \h` / `SEQ Bảng \* ARABIC \h` (ẩn) để giữ nguyên số ghi tay trong Markdown (bao gồm `Bảng PL1.1`–`PL4.1`) đồng thời vẫn xuất hiện đủ trong Danh mục hình và Danh mục bảng sau khi Word cập nhật trường.
- **Bảng rộng:** Các bảng có từ 7 cột trở lên (6 bảng: Bảng 3.7, 5.2, 5.7, 5.13, PL1.1, PL2.1) được chuyển sang style chữ nhỏ `Small` để tránh tràn lề; vẫn nên rà soát lại độ rộng cột khi xem in trong Word.
- **Nội dung đang chờ hoàn thiện trong bản nháp:** Mục `5.10` chờ dữ liệu OOD-01, Chương 6 có 3 chỗ giữ chỗ hình (`6.1`, `6.2`, `6.3`), phần đầu còn ngành/mã số và lời cảm ơn, và 3 mục tài liệu tham khảo còn ghi `(CẦN KIỂM)`.
