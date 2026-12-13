<!-- BÌA CHÍNH (không đánh số trang) -->

BỘ GIÁO DỤC VÀ ĐÀO TẠO — BỘ NÔNG NGHIỆP VÀ MÔI TRƯỜNG

TRƯỜNG ĐẠI HỌC THỦY LỢI

NGUYỄN NGỌC TÂN

NGHIÊN CỨU PHÁT HIỆN TIẾNG NÓI GIẢ MẠO TIẾNG VIỆT DỰA TRÊN MÔ HÌNH XLS-R VÀ KỸ THUẬT TINH CHỈNH TỪNG PHẦN

ĐỒ ÁN TỐT NGHIỆP

HÀ NỘI, NĂM 2027

<!-- BÌA PHỤ (không đánh số trang) -->

BỘ GIÁO DỤC VÀ ĐÀO TẠO — BỘ NÔNG NGHIỆP VÀ MÔI TRƯỜNG

TRƯỜNG ĐẠI HỌC THỦY LỢI

NGUYỄN NGỌC TÂN

NGHIÊN CỨU PHÁT HIỆN TIẾNG NÓI GIẢ MẠO TIẾNG VIỆT DỰA TRÊN MÔ HÌNH XLS-R VÀ KỸ THUẬT TINH CHỈNH TỪNG PHẦN

Ngành: Trí tuệ nhân tạo và Khoa học dữ liệu

Mã số: TLA126

NGƯỜI HƯỚNG DẪN: PGS.TS. Nguyễn Quang Hoan

HÀ NỘI, NĂM 2027

<!-- TỜ NHIỆM VỤ ĐỒ ÁN: bản giấy do khoa cấp, chèn bản quét khi dựng -->

# LỜI CAM ĐOAN

Tác giả xin cam đoan đây là Đồ án tốt nghiệp của bản thân tác giả. Các kết quả trong Đồ án tốt nghiệp này là trung thực, không sao chép từ bất kỳ một nguồn nào và dưới bất kỳ hình thức nào. Việc tham khảo các nguồn tài liệu (nếu có) đã được thực hiện trích dẫn và ghi nguồn tài liệu tham khảo đúng quy định.

Tác giả ĐATN

(Chữ ký)

Nguyễn Ngọc Tân

# LỜI CẢM ƠN

Để hoàn thành đồ án tốt nghiệp này, tác giả đã nhận được rất nhiều sự giúp đỡ, hướng dẫn và động viên. Tác giả xin bày tỏ lòng biết ơn chân thành tới tất cả.

Trước hết, tác giả xin gửi lời cảm ơn sâu sắc tới PGS.TS. Nguyễn Quang Hoan, người đã tận tình hướng dẫn, định hướng nghiên cứu và đưa ra những góp ý quý báu trong suốt quá trình thực hiện đồ án. Sự chỉ bảo của thầy giúp tác giả không chỉ hoàn thành đề tài mà còn hình thành cách làm việc cẩn thận, trung thực với số liệu.

Tác giả xin chân thành cảm ơn các thầy cô Khoa Công nghệ thông tin, Trường Đại học Thủy Lợi đã truyền đạt kiến thức nền tảng và tạo điều kiện thuận lợi cho tác giả trong suốt những năm học tập tại trường. Tác giả cũng cảm ơn nhóm tác giả bộ dữ liệu VSASV đã công bố dữ liệu cho cộng đồng nghiên cứu, cùng các nền tảng Kaggle và Google Colab đã cung cấp tài nguyên tính toán để thực hiện các thí nghiệm.

Cuối cùng, tác giả xin gửi lời cảm ơn tới gia đình và bạn bè, những người đã luôn ở bên động viên, ủng hộ tác giả trong quá trình học tập và thực hiện đồ án.

Do thời gian và kiến thức còn hạn chế, đồ án khó tránh khỏi những thiếu sót. Tác giả rất mong nhận được ý kiến đóng góp của các thầy cô để đồ án được hoàn thiện hơn.

Tác giả xin chân thành cảm ơn!

Hà Nội, ngày ... tháng ... năm 2027

Sinh viên

Nguyễn Ngọc Tân

# TÓM TẮT

Kỹ thuật tổng hợp và chuyển đổi giọng nói ngày càng tạo ra tiếng nói giả khó phân biệt với tiếng nói thật, đe dọa các hệ thống xác thực bằng giọng nói. Đồ án nghiên cứu bài toán phát hiện tiếng nói giả mạo tiếng Việt dưới dạng phân loại nhị phân bonafide/spoof, dựa trên mô hình biểu diễn tự giám sát đa ngôn ngữ XLS-R và kỹ thuật tinh chỉnh từng phần.

Dữ liệu là bản phát hành công khai của bộ VSASV. Đồ án xây dựng giao thức chia tập theo người nói, khử trùng nội dung theo mã băm, với tập huấn luyện 15.885 mẫu, tập phát triển 38.777 mẫu và tập kiểm thử 30.698 mẫu; âm thanh được chuẩn hóa về mono 16 kHz, đoạn 4 giây. Ba mô hình được so sánh trên cùng giao thức, mỗi mô hình ba hạt giống: mô hình cơ sở LFCC–LCNN (B0); XLS-R 300M đóng băng (X0), tức giữ nguyên bộ mã hóa XLS-R và chỉ huấn luyện bộ phân loại; và XLS-R tinh chỉnh từng phần (X1), tức mở 8 tầng Transformer cuối để cập nhật cùng bộ phân loại. Tập kiểm thử chỉ được chấm một lần sau khi mọi mô hình đã được đăng ký, với ngưỡng cố định chọn trên tập phát triển.

Trên tập kiểm thử, EER trung bình là 9,99% với B0, 3,78% với X0 và 0,95% với X1; X1 thấp hơn cả B0 và X0 với khoảng tin cậy bootstrap ghép cặp theo người nói không chứa 0 ở cả ba hạt giống. Gấp đôi dữ liệu huấn luyện giảm EER của X1 xuống 0,49%. Phân tích đường tắt cho thấy X1 không dựa vào dấu vết tần số lấy mẫu của dữ liệu: biến thể huấn luyện trên âm thanh lọc thông thấp 7 kHz đạt EER tương đương 0,89%, trong khi mô hình cơ sở phụ thuộc mạnh vào dải tần cao. Tuy nhiên, các mô hình vẫn dựa một phần vào khoảng lặng và nền nhiễu gắn với quy trình tạo dữ liệu giả mạo, nên EER thấp cần được hiểu là con số lạc quan so với điều kiện thực tế. Phép thử định tính trên 90 tệp tự thu cho thấy các mô hình phát hiện phần lớn tiếng nói tổng hợp nhưng hầu như không phát hiện được phát lại qua thiết bị khác. Đồ án cũng xây dựng một chương trình minh họa chạy ngoại tuyến với giao diện web và dòng lệnh, cho kết quả nhất quán với quy trình đánh giá.

**Từ khóa:** phát hiện tiếng nói giả mạo, chống giả mạo giọng nói, XLS-R, wav2vec 2.0, tinh chỉnh từng phần, LFCC, LCNN, VSASV, học đường tắt.

# DANH MỤC CÁC TỪ VIẾT TẮT VÀ GIẢI THÍCH CÁC THUẬT NGỮ

<!-- Xếp theo A, B, C; bổ sung khi viết các chương -->

| Viết tắt | Tiếng Anh | Giải thích |
|---|---|---|
| AP | Adversarial perturbation | Nhiễu đối kháng (trong VSASV: adversarial attack) |
| ASV | Automatic speaker verification | Xác thực người nói tự động |
| B0, B0 v2 | — | Mô hình cơ sở LFCC–LCNN; v2 là bản huấn luyện lại sau khi sửa lỗi LFCC phụ thuộc lô |
| BCE | Binary cross-entropy | Hàm mất mát entropy chéo nhị phân |
| CI | Confidence interval | Khoảng tin cậy |
| CM | Countermeasure | Bộ phát hiện giả mạo |
| CNN | Convolutional neural network | Mạng nơ-ron tích chập |
| dBFS | Decibels relative to full scale | Đề-xi-ben so với mức tối đa của tín hiệu số |
| DCT | Discrete cosine transform | Biến đổi cosin rời rạc |
| EER | Equal error rate | Tỷ lệ lỗi bằng nhau |
| FFT | Fast Fourier transform | Biến đổi Fourier nhanh |
| FIR | Finite impulse response | Bộ lọc đáp ứng xung hữu hạn |
| FNR | False negative rate | Tỷ lệ bỏ sót (spoof bị nhận là bonafide) |
| FPR | False positive rate | Tỷ lệ báo nhầm (bonafide bị nhận là spoof) |
| GPU | Graphics processing unit | Bộ xử lý đồ họa |
| HTTP | Hypertext transfer protocol | Giao thức truyền siêu văn bản |
| JSON | JavaScript object notation | Định dạng tệp dữ liệu có cấu trúc dạng văn bản |
| LA | Logical access | Truy cập logic |
| LCNN | Light convolutional neural network | Mạng tích chập nhẹ |
| LFCC | Linear frequency cepstral coefficients | Hệ số cepstral theo thang tần số tuyến tính |
| LoRA | Low-rank adaptation | Tinh chỉnh bằng ma trận hạng thấp |
| MFCC | Mel-frequency cepstral coefficients | Hệ số cepstral theo thang Mel |
| MFM | Max-Feature-Map | Chọn cực đại giữa các bản đồ đặc trưng |
| OOD | Out-of-distribution | Ngoài phân bố dữ liệu huấn luyện |
| PA | Physical access | Truy cập vật lý |
| RMS | Root mean square | Căn quân phương, dùng đo mức năng lượng tín hiệu |
| ROC-AUC | Area under the ROC curve | Diện tích dưới đường cong ROC |
| RQ, SQ | Research question, sub-question | Câu hỏi nghiên cứu chính, câu hỏi phụ |
| SHA-256 | Secure hash algorithm 256-bit | Hàm băm dùng kiểm tra toàn vẹn tệp |
| SSL | Self-supervised learning | Học tự giám sát |
| STFT | Short-time Fourier transform | Biến đổi Fourier thời gian ngắn |
| TF32 | TensorFloat-32 | Chế độ tính số thực rút gọn trên GPU |
| TTS | Text-to-speech | Tổng hợp tiếng nói từ văn bản |
| VC | Voice conversion | Chuyển đổi giọng nói |
| VCTK | Voice Cloning Toolkit corpus | Kho tiếng nói tiếng Anh dùng xây dựng ASVspoof 2019 |
| X0 | — | XLS-R 300M đóng băng bộ mã hóa, chỉ huấn luyện bộ phân loại |
| X1 | — | XLS-R 300M tinh chỉnh từng phần, mở 8 tầng Transformer cuối |
| X1A | — | X1 có tăng cường khoảng lặng và nhiễu nền khi huấn luyện |
| X1R | — | X1 với đầu vào lọc thông thấp 7 kHz |
| XLS-R | Cross-lingual speech representations | Mô hình biểu diễn tiếng nói đa ngôn ngữ dựa trên wav2vec 2.0 |
| ×2 | — | Thí nghiệm huấn luyện trên tập dữ liệu gấp đôi (31.770 mẫu) |
