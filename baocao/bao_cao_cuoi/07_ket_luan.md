# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

<!-- Tiêu đề không đánh số chương (style Heading 1N khi dựng .docx). Mọi số liệu đã có nguồn ở Chương 3–6; nguồn chính: reports/test_results_v1.md, reports/error_analysis_v1.md, reports/shortcut_probe_sc02*.md, reports/demo_parity.md. -->

## Kết quả đạt được

Đồ án đã xây dựng và đánh giá một hệ thống phát hiện tiếng nói giả mạo tiếng Việt dạng phân loại nhị phân bonafide/spoof, dựa trên mô hình biểu diễn tự giám sát XLS-R và kỹ thuật tinh chỉnh từng phần, trên bản phát hành công khai của bộ dữ liệu VSASV. Các kết quả chính như sau.

**Về dữ liệu và giao thức.** Đồ án đã kiểm kê bản phát hành công khai và chỉ ra các khác biệt so với bài báo gốc, đặc biệt nhóm replay chỉ còn 1,32% và toàn bộ mẫu VC có tần số lấy mẫu gốc khác các nhóm còn lại. Trên cơ sở đó, đồ án xây dựng một giao thức tách người nói, khử trùng nội dung theo mã băm, với tập huấn luyện 15.885 mẫu (và 31.770 mẫu ở thí nghiệm ×2), tập phát triển 38.777 mẫu và tập kiểm thử 30.698 mẫu, không có người nói hay nội dung trùng giữa các tập. Tập kiểm thử chỉ được chấm một lần sau khi toàn bộ 18 mô hình đã được đăng ký, qua cổng chấm có khóa.

**Về mô hình.** Đồ án đã cài đặt và huấn luyện, mỗi cấu hình ba hạt giống, mô hình cơ sở LFCC–LCNN (B0), XLS-R 300M đóng băng (X0) và XLS-R tinh chỉnh 8 tầng Transformer cuối (X1), cùng ba biến thể X1R, ×2 và X1A. Trong quá trình này, đồ án phát hiện và sửa lỗi LFCC phụ thuộc lô của mô hình cơ sở, và xây dựng cơ chế huấn luyện có thể tiếp tục chính xác qua nhiều phiên GPU.

**Về câu hỏi nghiên cứu.** Trên tập kiểm thử, với ngưỡng cố định chọn trên tập phát triển:

- **RQ1:** XLS-R vượt rõ mô hình cơ sở. EER trung bình là 9,99% với B0, 3,78% với X0 và 0,95% với X1; hiệu EER ghép cặp theo người nói giữa B0 và X1 là 9,04 điểm %, khoảng tin cậy 95% không chứa 0 ở cả ba hạt giống.
- **RQ2:** Tinh chỉnh từng phần vượt rõ đóng băng. X1 giảm EER so với X0 2,83 điểm %, khoảng tin cậy không chứa 0 ở cả ba hạt giống, và giảm tỷ lệ bỏ sót VC từ 8,92% xuống 1,55%. Chi phí huấn luyện mỗi epoch tăng khoảng 63% thời gian và 66% bộ nhớ GPU, chi phí suy luận không đổi.
- **SQ1:** X1 không dựa vào dấu vết tần số lấy mẫu: biến thể X1R không được thấy dải trên 7 kHz đạt EER 0,89%, không khác biệt có ý nghĩa với X1, và lọc thông thấp 7 kHz lúc chấm gần như không ảnh hưởng X1. Ngược lại, B0 phụ thuộc mạnh vào dải tần cao. Tuy nhiên, cả hai loại mô hình đều dựa một phần vào khoảng lặng hai đầu và nền nhiễu, những đặc điểm gắn với quy trình tạo dữ liệu VC; mức phụ thuộc của X1 tăng khi gấp đôi dữ liệu.
- **SQ2:** Gấp đôi dữ liệu huấn luyện giảm EER của X1 từ 0,95% xuống 0,49% và của B0 từ 9,99% xuống 6,28%; mức giảm tương đối của hai mô hình tương đương nhau.

**Về sản phẩm.** Đồ án đã xây dựng chương trình minh họa chạy ngoại tuyến trên CPU với giao diện web và dòng lệnh, dùng mô hình chọn theo tập phát triển, xử lý tệp dài bằng cửa sổ trượt và cho cùng quyết định với quy trình đánh giá chính thức trên các mẫu kiểm tra. Toàn bộ mã nguồn có kiểm thử tự động, mọi con số trong báo cáo đều truy được về báo cáo do mã nguồn sinh ra, và mọi thay đổi giao thức đều được ghi thành quyết định có lý do.

## Đóng góp

Đồ án không đề xuất kiến trúc mới. Đóng góp chính là: (1) một đánh giá có hệ thống, có đăng ký trước và chấm tập kiểm thử một lần, của LFCC–LCNN và XLS-R với hai chiến lược sử dụng cho phát hiện tiếng nói giả mạo tiếng Việt; (2) một giao thức dữ liệu sạch rò rỉ trên bản phát hành công khai của VSASV; (3) phân tích minh bạch các đường tắt trong dữ liệu, cho thấy EER rất thấp chưa đồng nghĩa với khả năng phát hiện giả mạo trong điều kiện thực tế; (4) kết quả về ảnh hưởng của quy mô dữ liệu; và (5) một chương trình minh họa nhất quán với quy trình đánh giá.

## Hạn chế

- **Dữ liệu:** kết quả chỉ áp dụng cho bản phát hành công khai của VSASV. Nhóm replay quá nhỏ để kết luận, chỉ có hai loại tấn công chính (VC và AP), và tập huấn luyện chỉ bằng khoảng 10,5% (21% ở ×2) tập huấn luyện gốc. Tấn công chưa thấy và điều kiện kênh truyền khác chỉ được quan sát định tính trên 90 tệp tự thu của một người nói: các mô hình phát hiện phần lớn tiếng nói TTS nhưng hầu như không phát hiện được phát lại qua loa máy tính xách tay.
- **Đường tắt:** các mô hình dựa một phần vào khoảng lặng và nền nhiễu của dữ liệu VC; tăng cường dữ liệu (X1A) giảm được mức phụ thuộc nhưng làm EER tăng. EER trên tập kiểm thử vì vậy là con số lạc quan so với điều kiện thực tế. Đường tắt từ codec hay nguồn thu âm không kiểm được do thông tin mô tả không có trường tương ứng.
- **Thực nghiệm:** lưới siêu tham số nhỏ, tốc độ học cố định, X0 chưa hội tụ ở trần 10 epoch và cấu hình X1 tốt nhất nằm ở biên lưới; các so sánh ghép cặp không hiệu chỉnh cho so sánh nhiều lần; phân tích lỗi và X1A là hậu nghiệm.
- **Chương trình minh họa:** quy tắc tổng hợp nhiều cửa sổ cho tệp dài chưa được đánh giá định lượng.

## Hướng phát triển

1. **Giảm phụ thuộc đường tắt:** chuẩn hóa khoảng lặng và nền nhiễu ngay ở bước tiền xử lý cho mọi lớp (ví dụ cắt khoảng lặng bằng bộ phát hiện tiếng nói), tăng cường dữ liệu đa dạng hơn (nhiễu thực, tiếng vang, codec), và chạy đủ ba hạt giống cho X1A để ước lượng đúng sự đánh đổi giữa EER và độ bền.
2. **Mở rộng dữ liệu:** dùng toàn bộ tập huấn luyện của bản phát hành, bổ sung dữ liệu giả mạo tiếng Việt từ các hệ thống TTS và VC hiện đại, thu thêm tiếng nói thật và replay trong nhiều điều kiện thiết bị và môi trường để xây dựng tập đánh giá ngoài phân bố có quy mô định lượng được.
3. **Mô hình:** mở rộng lưới số tầng tinh chỉnh (12 tầng hoặc toàn bộ), dùng lịch tốc độ học có khởi động, thử các bộ phân loại mạnh hơn như AASIST trên đặc trưng XLS-R, và các kỹ thuật tinh chỉnh hiệu quả tham số như LoRA hoặc adapter.
4. **Đánh giá:** đánh giá tấn công chưa thấy bằng các tập mở đã tạo, đánh giá chéo với dữ liệu tiếng Anh (ASVspoof) để đo khả năng chuyển miền, và đánh giá định lượng quy tắc tổng hợp cửa sổ cho tệp dài.
5. **Ứng dụng:** tối ưu suy luận (lượng tử hóa, chưng cất sang mô hình nhỏ) để chạy thời gian thực, và kết hợp bộ phát hiện giả mạo với hệ thống xác thực người nói tiếng Việt.

Tóm lại, đồ án cho thấy XLS-R với tinh chỉnh từng phần là hướng tiếp cận hiệu quả cho phát hiện tiếng nói giả mạo tiếng Việt, đồng thời chỉ ra rằng việc đánh giá đúng một bộ phát hiện giả mạo đòi hỏi không chỉ EER thấp trên tập kiểm thử mà còn cả phân tích có hệ thống các đường tắt trong dữ liệu.
