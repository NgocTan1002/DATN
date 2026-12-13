# CHƯƠNG 4 PHƯƠNG PHÁP VÀ CÀI ĐẶT HỆ THỐNG

Chương này trình bày kiến trúc tổng thể của hệ thống, cấu trúc và cấu hình huấn luyện của mô hình cơ sở B0 và hai cấu hình XLS-R (X0, X1), các biến thể dùng cho thí nghiệm bổ sung, quy tắc huấn luyện và chọn mô hình chung, cơ chế huấn luyện có thể tiếp tục chính xác, hạ tầng tính toán, sổ đăng ký mô hình với cổng chấm tập kiểm thử, và cách kiểm soát chất lượng mã nguồn.

## 4.1 Kiến trúc tổng thể

Hệ thống được tổ chức thành các tầng có ranh giới rõ ràng (Hình 4.1):

1. **Tổ chức dữ liệu:** kiểm kê thông tin mô tả, chia tập theo người nói, khử trùng nội dung, tạo danh sách mẫu và dữ liệu đóng gói (Chương 3).
2. **Tiền xử lý:** đưa về mono 16 kHz, chuẩn hóa theo đỉnh, tạo đoạn 4 giây (mục 3.7).
3. **Mô hình:** trích xuất đặc trưng và phân loại bằng B0 hoặc XLS-R (X0, X1 và các biến thể).
4. **Điều khiển huấn luyện:** vòng huấn luyện, đánh giá sau mỗi epoch, dừng sớm, lưu và tiếp tục trạng thái.
5. **Đánh giá:** EER, ROC-AUC, macro-F1, ngưỡng chọn trên dev và khoảng tin cậy bootstrap theo người nói.
6. **Vận hành:** máy cục bộ cho phát triển và huấn luyện B0, GPU đám mây (Kaggle, Google Colab) cho XLS-R.
7. **Sổ đăng ký mô hình và cổng chấm tập kiểm thử:** đóng băng danh sách mô hình, chấm mỗi mô hình đúng một lần.
8. **Suy luận và chương trình minh họa:** chấm tệp âm thanh bất kỳ bằng mô hình đã chọn trên dev (Chương 6).

![Hình 4.1 Kiến trúc tổng thể của hệ thống](../../docs/figures/hinh_3_1_kien_truc_tong_the.png)

Ba nguyên tắc thiết kế xuyên suốt các tầng:

- **Danh tính lượt chạy:** mỗi lượt huấn luyện được xác định bởi mã băm của danh sách mẫu, dữ liệu đóng gói, cấu hình, hạt giống, chính sách biên độ, kích thước lô, bộ tối ưu và tốc độ học. Danh tính được lưu trong trạng thái lưu; khi tiếp tục huấn luyện, bộ điều khiển từ chối chạy nếu bất kỳ thành phần nào lệch.
- **Kiểm tra sớm và dừng có thông báo:** bộ đọc dữ liệu kiểm tra cấu trúc, nhãn, người nói, phân mảnh và tần số lấy mẫu ngay khi đọc; lỗi được báo bằng thông điệp rõ ràng thay vì để quá trình huấn luyện tiếp tục với đầu vào sai.
- **Mọi thay đổi giao thức có quyết định ghi lại:** mỗi thay đổi về dữ liệu, mô hình, chỉ số hay quy trình được ghi thành một quyết định có mã số, lý do, giới hạn và phạm vi áp dụng trước khi thực hiện. Quyết định sau có thể thay thế quyết định trước, nhưng quyết định cũ không bị xóa, để có thể truy lại lịch sử.

## 4.2 Mô hình cơ sở B0: LFCC–LCNN

### 4.2.1 Kiến trúc

Mô hình cơ sở B0 gồm bộ trích xuất LFCC và mạng LCNN có cơ chế Max-Feature-Map (mục 2.4, 2.5). Đặc trưng LFCC dùng 80 bộ lọc tam giác tuyến tính trên dải 0–8.000 Hz và giữ 60 hệ số đầu; phổ được tính bằng FFT 512 điểm, cửa sổ Hann 400 mẫu (25 ms) và bước nhảy 160 mẫu (10 ms). Với đoạn 4 giây ở 16 kHz (64.000 mẫu), đầu ra có kích thước 60 × 401. Cấu trúc chi tiết ở Bảng 4.1.

Bảng 4.1 Kiến trúc mô hình cơ sở B0

| Thành phần | Cấu hình |
|---|---|
| Đầu vào | Dạng sóng 64.000 mẫu, 16 kHz, chuẩn hóa theo đỉnh |
| Đặc trưng | LFCC 60 hệ số × 401 khung, tính riêng từng mẫu |
| Khối tích chập 1–4 | Tích chập 2 chiều với số kênh đầu ra 2 × {32, 64, 128, 128}, kích thước nhân {5, 3, 3, 3}, theo sau là MFM (giảm một nửa số kênh) |
| Gộp | Gộp cực đại 2 × 2 sau các khối 1, 2, 3; gộp trung bình thích nghi về 1 × 1 |
| Bộ phân loại | Tuyến tính 128 → 128 → MFM → loại bỏ ngẫu nhiên (dropout) 0,2 → tuyến tính 64 → 1 |
| Đầu ra | Một logit cho lớp spoof trên mỗi đoạn |
| Hàm mất mát | Entropy chéo nhị phân trên logit |
| Số tham số huấn luyện | 498.113 |

<!-- nguồn: configs/lfcc_lcnn.json (lfcc, lcnn), src/models/lfcc_lcnn.py (LightCNNBaseline), reports/b0_smoke_training.md (498,113 tham số) -->

### 4.2.2 Lỗi LFCC phụ thuộc lô và cách khắc phục

Trong quá trình phát triển, đồ án phát hiện một lỗi trong cách dùng thư viện torchaudio để tính LFCC. Khi chuyển năng lượng dải lọc sang thang dB, thư viện giới hạn dải động bằng cách kẹp mọi giá trị thấp hơn mức cực đại 80 dB. Hàm này coi chiều thứ ba từ cuối của tensor là chiều kênh; với đầu vào dạng (lô, mẫu), chiều chứa các mẫu trong lô bị hiểu nhầm, nên mức cực đại được tính chung cho cả lô thay vì riêng từng mẫu. Hệ quả là đặc trưng của một mẫu phụ thuộc vào các mẫu khác cùng lô, cả khi huấn luyện lẫn khi đánh giá.

Lỗi này vi phạm một yêu cầu cơ bản: đặc trưng của một mẫu chỉ được phụ thuộc chính mẫu đó. Nếu không, ngưỡng chọn trên dev (chấm theo lô) không chuyển được sang suy luận từng tệp ở chương trình minh họa. Cách khắc phục là thêm một chiều kênh đơn trước khi tính LFCC để mức cực đại được tính riêng cho từng mẫu, kèm kiểm thử hồi quy xác nhận đặc trưng không đổi khi thay đổi thành phần hoặc thứ tự lô. Toàn bộ B0 được huấn luyện lại với LFCC đã sửa (gọi là **B0 v2**); các kết quả B0 cũ chỉ được giữ làm lịch sử. Ảnh hưởng định lượng của lỗi được trình bày ở Chương 5.

<!-- nguồn: src/models/lfcc_lcnn.py (lfcc_features, docstring); docs/decisions.md D027; reports/lfcc_batch_effect.md -->

### 4.2.3 Cấu hình huấn luyện

Bảng 4.2 Cấu hình huấn luyện B0 v2

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | Huấn luyện 15.885 mẫu (×2: 31.770 mẫu); chọn trạng thái lưu trên dev-full 38.777 mẫu |
| Bộ tối ưu, tốc độ học | Adam, 10⁻³ cố định; không lịch điều chỉnh tốc độ học, không cắt chuẩn gradient |
| Độ chính xác số | Số thực 32 bit, không dùng độ chính xác hỗn hợp |
| Kích thước lô | 8 |
| Số epoch | Tối đa 10 (1.986 bước/epoch ở ×1; 3.972 bước/epoch ở ×2) |
| Hạt giống huấn luyện | 2026, 2027, 2028 (áp cho khởi tạo, bộ lấy mẫu và cắt ngẫu nhiên); hạt giống dữ liệu cố định 2026 |
| Phần cứng | CPU máy cục bộ, đọc dữ liệu đóng gói |

<!-- nguồn: configs/b0_v2_training.json, configs/b0_v2_training_scale2.json -->

Ba lượt B0 v2 đầu tiên được chạy với trần 3 epoch theo đặc tả cũ. Khi quy tắc chung 10 epoch được áp dụng cho mọi mô hình (mục 4.5), ba lượt này được nối dài từ trạng thái lưu cuối thay vì chạy lại: điều này hợp lệ vì cả ba đều kết thúc do chạm trần và chưa có epoch nào không cải thiện, nên lượt nối dài trùng với một lượt chạy liền 10 epoch. Tính trùng khớp này được chứng minh bằng kiểm thử trên mô hình nhỏ cho kết quả giống nhau từng bit.

<!-- nguồn: docs/decisions.md D028 mục 3 -->

## 4.3 Mô hình chính: XLS-R kết hợp bộ phân loại nhị phân

### 4.3.1 Kiến trúc

Hình 4.2 minh họa kiến trúc mô hình XLS-R của đồ án. Đoạn âm thanh 16 kHz dài 4 giây (sau chuẩn hóa theo đỉnh) được chuẩn hóa riêng từng đoạn về trung bình 0, phương sai 1 theo bộ xử lý của mô hình tiền huấn luyện:

$$
\tilde{x}[n] = \frac{x[n] - \bar{x}}{\sqrt{\sigma_x^2 + \epsilon}}, \qquad \epsilon = 10^{-7}
$$

trong đó $\bar{x}$ và $\sigma_x^2$ là trung bình và phương sai của các mẫu trong đoạn. Tín hiệu sau đó được đưa qua XLS-R 300M (24 tầng Transformer, chiều ẩn 1.024); với đoạn 4 giây, đầu ra là chuỗi 199 khung × 1.024 chiều. Phép gộp thống kê (mục 2.7) ghép trung bình và độ lệch chuẩn theo thời gian thành vectơ 2.048 chiều. Bộ phân loại gồm tầng tuyến tính 2.048 → 128, hàm ReLU, loại bỏ ngẫu nhiên với xác suất 0,2 và tầng tuyến tính 128 → 1 cho ra logit của lớp spoof.

![Hình 4.2 Kiến trúc mô hình XLS-R kết hợp bộ phân loại nhị phân](../../docs/figures/hinh_3_2_kien_truc_xlsr_du_kien.png)

<!-- nguồn: src/models/xlsr.py (MeanStdPooling, XLSRBinaryClassifier), configs/xlsr_pretrained_candidate.json (24 tầng, 1.024), reports/xlsr_t14_weights_verification.json (1.269.737.156 byte, 199 khung), D026 mục 1 (epsilon 1e-7). Hình dùng ký hiệu k cho số tầng mở; nội dung hình không có chữ "dự kiến". -->

Trọng số tiền huấn luyện là bản XLS-R 300M công khai, được cố định phiên bản, kiểm mã băm (1.269.737.156 byte) và nạp ngoại tuyến để mọi lượt chạy dùng đúng một bộ trọng số. Chuẩn hóa từng đoạn được chọn vì cấu hình tiền huấn luyện của trọng số này bật chuẩn hóa đầu vào; dùng đúng phân phối đầu vào lúc tiền huấn luyện là lựa chọn mặc định dễ biện luận. Đây là lựa chọn có lý do, không phải giá trị tối ưu bằng thực nghiệm. Cần lưu ý chuẩn hóa này làm XLS-R gần như bất biến với biên độ, trong khi B0 phụ thuộc chính sách chuẩn hóa theo đỉnh.

### 4.3.2 Đóng băng và tinh chỉnh từng phần

Hai cấu hình chính khác nhau ở phần tham số được cập nhật (Bảng 4.3):

- **X0 (đóng băng):** toàn bộ bộ mã hóa XLS-R được giữ cố định và chạy trong chế độ không tính gradient; chỉ bộ phân loại được huấn luyện.
- **X1 (tinh chỉnh từng phần):** mở $k$ tầng Transformer cuối của bộ mã hóa cùng bộ phân loại; dùng hai nhóm tốc độ học riêng, tốc độ học của bộ mã hóa nhỏ hơn nhiều so với bộ phân loại (mục 2.8).

Bảng 4.3 Số tham số được cập nhật theo số tầng mở

| Cấu hình | Số tầng mở | Số tham số được cập nhật |
|---|---:|---:|
| X0 | 0 | 262.401 |
| X1 | 2 | 25.454.849 |
| X1 | 4 | 50.647.297 |
| X1 | 8 | 101.032.193 |

<!-- nguồn: reports/xlsr_t14_cuda_benchmark.md (cột Trainable) -->

Mỗi tầng Transformer mở thêm khoảng 12,6 triệu tham số. Cấu hình X1 cuối mở 8 tầng, cập nhật khoảng 101 triệu tham số, tức khoảng một phần ba mô hình.

Trong huấn luyện, phần bộ mã hóa luôn ở chế độ đánh giá; chỉ các tầng được mở và bộ phân loại ở chế độ huấn luyện. Cấu hình tiền huấn luyện công bố có bật kỹ thuật bỏ tầng ngẫu nhiên (LayerDrop, xác suất 0,1) và che phổ (SpecAugment), nhưng với cách dùng này hai kỹ thuật thực tế không hoạt động. Cấu hình khai báo và cấu hình hiệu lực được ghi riêng trong danh tính của từng lượt chạy để tránh hiểu nhầm.

<!-- nguồn: docs/decisions.md D029 -->

### 4.3.3 Cấu hình huấn luyện

Bảng 4.4 Cấu hình huấn luyện XLS-R

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | Huấn luyện 15.885 mẫu (×2: 31.770 mẫu); chọn trạng thái lưu và ngưỡng trên dev-full 38.777 mẫu |
| Bộ tối ưu | Adam hai nhóm tham số; tốc độ học cố định, không lịch điều chỉnh, không cắt chuẩn gradient |
| Tốc độ học | Bộ phân loại 10⁻³; bộ mã hóa 10⁻⁵ hoặc 3·10⁻⁵ (chỉ X1) |
| Số tầng mở | X0: 0; X1: thử {2, 4, 8}; X1 cuối: 8 tầng, tốc độ học bộ mã hóa 3·10⁻⁵ |
| Bộ phân loại | 128 đơn vị ẩn, loại bỏ ngẫu nhiên 0,2 |
| Kích thước lô, số epoch | Lô 16; tối đa 10 epoch |
| Độ chính xác số | Số thực 32 bit, không dùng độ chính xác hỗn hợp, tắt TF32 |
| Hạt giống huấn luyện | 2026, 2027, 2028 |
| Phần cứng | Kaggle, một GPU Tesla T4 cho mỗi lượt chạy |

<!-- nguồn: docs/decisions.md D028 mục 4; D034 ghi chú mở rộng (tắt TF32) -->

### 4.3.4 Quy trình chọn cấu hình X1

Số tầng mở và tốc độ học của bộ mã hóa được chọn theo một thứ tự đăng ký trước, chỉ dùng dev-full:

1. Với hạt giống 2026, huấn luyện X1 với 2, 4 và 8 tầng mở ở tốc độ học bộ mã hóa 10⁻⁵, cùng X0.
2. Mức tầng có EER dev-full thấp nhất được thử thêm với tốc độ học 3·10⁻⁵. Cấu hình X1 cuối là cặp (số tầng, tốc độ học) có EER dev-full thấp nhất. Khi hòa, ưu tiên ít tầng hơn và tốc độ học thấp hơn.
3. Cấu hình X1 cuối và X0 được huấn luyện thêm với hai hạt giống 2027 và 2028.

Lưới chỉ gồm ba mức tầng và hai tốc độ học để giữ chi phí trong hạn mức GPU; mức 1 và 12 tầng không được thử. Kết quả lựa chọn được trình bày ở Chương 5; cấu hình cuối là X1-L8-lr3e-5 (8 tầng, tốc độ học bộ mã hóa 3·10⁻⁵).

<!-- nguồn: docs/decisions.md D028 mục 1, 5 -->

## 4.4 Các biến thể cho thí nghiệm bổ sung

Ngoài ba mô hình chính, đồ án xây dựng ba biến thể để trả lời các câu hỏi phụ. Mỗi biến thể giữ nguyên cấu hình của mô hình gốc và chỉ thay đổi đúng một yếu tố (Bảng 4.5).

Bảng 4.5 Tổng hợp các mô hình và biến thể

| Mô hình | Mô tả | Dữ liệu huấn luyện | Hạt giống | Chấm test |
|---|---|---|---|---|
| B0 v2 | LFCC–LCNN | 15.885 | 3 | Có (sổ chính) |
| X0 | XLS-R đóng băng | 15.885 | 3 | Có (sổ chính) |
| X1 | XLS-R mở 8 tầng, lr 3·10⁻⁵ | 15.885 | 3 | Có (sổ chính) |
| X1R | X1, đầu vào lọc thông thấp 7 kHz | 15.885 | 3 | Có (sổ phụ) |
| B0 v2 ×2 | B0 v2, gấp đôi dữ liệu | 31.770 | 3 | Có (sổ phụ) |
| X1 ×2 | X1, gấp đôi dữ liệu | 31.770 | 3 | Có (sổ phụ) |
| X1A | X1, tăng cường khoảng lặng và nhiễu nền | 15.885 | 1 | Không (chỉ dev) |

### 4.4.1 X1R: huấn luyện trên âm thanh lọc thông thấp 7 kHz

Phép can thiệp lúc chấm chỉ cho biết một mô hình đã học nhạy với dải tần cao đến đâu, nhưng không cho biết mô hình còn tốt bao nhiêu nếu ngay từ đầu không được thấy dải tần cao. Biến thể X1R trả lời câu hỏi này: cấu hình giống hệt X1 cuối, chỉ khác là mọi mẫu huấn luyện, dev-full và test-full đều đi qua bộ lọc thông thấp trước khi vào mô hình. Bộ lọc là bộ lọc FIR pha tuyến tính thiết kế bằng phương pháp cửa sổ sinc, 513 hệ số, cửa sổ Hann, tần số cắt 7.000 Hz, có bù trễ 256 mẫu và chuẩn hóa theo đỉnh lại sau khi lọc. Bộ lọc được áp lên đoạn 4 giây sau khi chuẩn hóa theo đỉnh và trước chuẩn hóa của XLS-R. Đây cũng chính là bộ lọc dùng trong phép can thiệp lúc chấm, để hai loại kết quả so được với nhau. Ngưỡng của X1R lấy tại điểm EER trên dev-full đã lọc.

Giới hạn: lọc 7 kHz bỏ cả thông tin hợp lệ ở dải cao chứ không chỉ dấu vết lấy mẫu lại, và X1R không được tinh chỉnh lại siêu tham số cho đầu vào đã lọc.

<!-- nguồn: docs/decisions.md D035 mục 1–3, Giới hạn -->

### 4.4.2 Thí nghiệm gấp đôi dữ liệu huấn luyện (×2)

Để đo ảnh hưởng của quy mô dữ liệu, X1 cuối và B0 v2 được huấn luyện lại trên tập ×2 gồm 31.770 mẫu (mục 3.5), mỗi mô hình ba hạt giống. Cấu hình giống hệt mô hình ×1, chỉ khác dữ liệu huấn luyện và số bước mỗi epoch được tính lại theo số mẫu. X1 ×2 chạy trên cùng loại GPU Kaggle T4 với X1 ×1, B0 ×2 chạy trên CPU như B0 v2, để so sánh ×1 với ×2 không lẫn yếu tố phần cứng. X0 và X1R không được chạy ở ×2.

Cần lưu ý đánh giá dev-full vẫn diễn ra sau mỗi epoch, nên ở ×2 khoảng cách giữa hai lần đánh giá tính theo số bước cập nhật dài gấp đôi so với ×1. Không có siêu tham số nào được điều chỉnh lại cho dữ liệu lớn hơn.

<!-- nguồn: docs/decisions.md D036 mục 4–6; configs/b0_v2_training_scale2.json (3.972 bước/epoch) -->

### 4.4.3 X1A: tăng cường khoảng lặng và nhiễu nền

Phép thử đường tắt về khoảng lặng và nhiễu nền (Chương 5) cho thấy X1 có dấu hiệu phụ thuộc vào các đặc điểm này. Biến thể X1A thử xem tăng cường dữ liệu có giảm mức phụ thuộc hay không. Cấu hình giống hệt X1 cuối ở quy mô ×1, chỉ thêm hai phép tăng cường khi huấn luyện, áp độc lập lên từng mẫu trên toàn bộ dạng sóng trước khi cắt đoạn 4 giây:

- **Cắt khoảng lặng hai đầu** với xác suất 0,5: cắt các khung đầu và cuối có năng lượng thấp hơn một ngưỡng lấy ngẫu nhiên trong khoảng [cực đại − 50 dB, cực đại − 30 dB] (khung 400 mẫu, bước 160 mẫu).
- **Cộng nhiễu trắng Gauss** với xác suất 0,5: công suất nhiễu thấp hơn năng lượng khung lớn nhất một lượng $L$ lấy ngẫu nhiên đều trong [40, 60] dB.

Hai phép áp cho mọi lớp như nhau, sau đó dạng sóng được chuẩn hóa theo đỉnh lại; dev và test giữ nguyên quy trình. X1A được quyết định sau khi đã có kết quả test, nên là thí nghiệm khám phá hậu nghiệm: chỉ một hạt giống, chỉ đánh giá trên dev, không đăng ký vào sổ nào và không được chấm test. Tiêu chí đánh giá được đăng ký trước khi huấn luyện (Chương 5).

<!-- nguồn: docs/decisions.md D038 mục 1–5 -->

## 4.5 Quy tắc huấn luyện và chọn mô hình chung

Để so sánh công bằng, mọi mô hình (B0, X0, X1 và các biến thể) dùng chung một quy tắc huấn luyện và chọn mô hình:

- **Trần epoch và dừng sớm:** tối đa 10 epoch; đánh giá toàn bộ dev-full sau mỗi epoch hoàn tất; dừng khi hai lần đánh giá liên tiếp không cải thiện EER (patience 2).
- **Chọn trạng thái lưu:** trạng thái lưu có EER dev-full thấp nhất; chỉ coi là cải thiện khi EER giảm nghiêm ngặt, nếu hòa thì giữ trạng thái lưu sớm hơn.
- **Ngưỡng:** ngưỡng tại điểm EER trên dev-full của chính trạng thái lưu được chọn; ngưỡng này được giữ cố định khi chấm test và khi chạy chương trình minh họa.
- **Hạt giống:** mỗi cấu hình chạy ba hạt giống huấn luyện 2026, 2027, 2028; kết quả báo cáo dạng trung bình ± độ lệch chuẩn mẫu. Không chọn hạt giống theo kết quả.

Trần 10 epoch và lưới siêu tham số là lựa chọn có lý do trong giới hạn hạn mức GPU, không phải tối ưu; một số mô hình có thể vẫn còn cải thiện sau epoch 10. Tiêu chí nâng trần epoch cho XLS-R được đăng ký trước khi biết kết quả, để tránh tùy ý kéo dài huấn luyện mô hình đang thắng. Ngoài ra, B0 và XLS-R vẫn khác kích thước lô (8 và 16), một khác biệt cần nêu khi so sánh.

<!-- nguồn: docs/decisions.md D028 mục 2, Giới hạn; D030 -->

## 4.6 Huấn luyện có thể tiếp tục chính xác

Phiên GPU trên Kaggle bị giới hạn thời gian, và một lượt huấn luyện XLS-R có thể kéo dài hơn một phiên; B0 v2 trên CPU cũng được chia thành nhiều lần chạy, mỗi lần tối đa 512 bước tối ưu. Để kết quả không phụ thuộc việc bị chia phiên, hệ thống được thiết kế như sau:

- **Nội dung trạng thái lưu:** tham số mô hình, trạng thái bộ tối ưu, số bước, epoch, vị trí đọc tiếp trong epoch, trạng thái bộ lấy mẫu, trạng thái bộ sinh số ngẫu nhiên của Python, NumPy, PyTorch và CUDA, lịch sử đánh giá, bộ đếm dừng sớm và danh tính lượt chạy.
- **Kho trạng thái lưu theo thế hệ:** mỗi lần lưu tạo một thế hệ mới không bị ghi đè; một tệp chỉ dẫn được ghi nguyên tử để trỏ tới thế hệ mới nhất và mô hình tốt nhất, kèm mã băm. Nếu phiên bị ngắt giữa chừng, thế hệ trước vẫn nguyên vẹn.
- **Bộ lấy mẫu có thể tiếp tục:** tái tạo đúng thứ tự lô từ hạt giống, epoch và vị trí đọc tiếp; mỗi mẫu có hạt giống cắt đoạn riêng suy ra từ hạt giống huấn luyện, epoch và chỉ số mẫu.

Để kiểm tra việc chia phiên không làm thay đổi kết quả, một lượt chạy liên tục được đối chiếu với lượt chạy dừng rồi tiếp tục bằng một tiến trình mới trên CPU (phép thử nhỏ trên dữ liệu thật, dừng ở bước 1 và tiếp tục tới bước 2), cho 12/12 tensor mô hình trùng tuyệt đối. Kiểm thử hồi quy trong quá trình này còn phát hiện và sửa một lỗi: bộ đọc dữ liệu tiêu thụ bộ sinh số ngẫu nhiên chung trước lớp dropout, được khắc phục bằng một bộ sinh riêng. Trên GPU, kiểm tra sau từng phiên của chuỗi huấn luyện B0 đầu tiên trên Kaggle xác nhận mọi thế hệ lưu được nạp lại giữ nguyên từng byte và chuỗi giá trị hàm mất mát nối tiếp khớp với phiên trước. Cơ chế này đã được dùng thực tế cho các lượt XLS-R khi phiên GPU hết hạn trước lúc huấn luyện xong.

<!-- nguồn: configs/b0_v2_training.json (sessions, checkpoint_contract); docs/plans/daily/2026-10-19.md (smoke 12/12 tensor, bước 1→2), docs/archive/current_state_2026-11-10.md dòng 112; reports/b0_full_session_*_verification.md (kiểm từng phiên B0 Kaggle); reports/xlsr_exact_resume_preflight.md -->

## 4.7 Hạ tầng tính toán

- **Máy cục bộ (CPU):** phát triển, kiểm thử, xử lý và đóng gói dữ liệu, huấn luyện B0 v2 (×1 và ×2), chấm test cho B0, các phép phân tích và chương trình minh họa.
- **Kaggle (GPU chính):** GPU Tesla T4. Mỗi phiên cấp hai GPU; hệ thống chạy tối đa hai lượt huấn luyện độc lập song song, mỗi lượt dùng một GPU, số thực 32 bit, tắt chế độ tăng tốc TF32 để kết quả tái tạo được. Toàn bộ X0, X1, X1R, X1 ×2 và X1A được huấn luyện trên Kaggle T4. Quy trình vận hành bằng dòng lệnh gồm: đóng gói mã nguồn có bản kê mã băm từng tệp, tạo bộ dữ liệu riêng tư, khởi chạy phiên, theo dõi trạng thái và tải kết quả. Bộ điều khiển trên Kaggle từ chối chạy nếu mã nguồn thực tế không khớp mã băm đã khai báo.
- **Google Colab (GPU bổ sung):** dùng để chấm test cho các mô hình XLS-R trên GPU Tesla T4, cùng loại GPU với lúc huấn luyện. Trước khi chấm, một phép kiểm tương đương được chạy trên toàn bộ dev-full 38.777 mẫu: EER không đổi, không mẫu nào đổi quyết định, chênh lệch điểm số lớn nhất 3,66·10⁻⁵.
- **Sao lưu:** dữ liệu, mã nguồn, trạng thái lưu và kết quả được sao lưu lên ổ đĩa đám mây; số tệp và mã băm được kiểm khớp sau mỗi lần sao lưu.

<!-- nguồn: docs/decisions.md D018, D033, D037 + ghi chú D037 30/11 (Colab T4); docs/current_state.md "PREGATE-02 T4" (ΔEER 0, 0 flips, max Δscore 3,66e-5); reports/drive01_upload.md, drive02_upload.md -->

## 4.8 Sổ đăng ký mô hình và cổng chấm tập kiểm thử

Nguyên tắc sử dụng tập kiểm thử (mục 3.9) được hiện thực hóa bằng hai thành phần phần mềm:

- **Sổ đăng ký mô hình:** một tệp JSON liệt kê từng mô hình được phép chấm, gồm mã mô hình, cấu hình, hạt giống, đường dẫn và mã băm SHA-256 của trạng thái lưu, ngưỡng dev-full và EER dev-full. Sổ được đóng băng bằng mã băm của chính nó; cấu hình chấm test ghi mã băm này, nên mọi thay đổi sổ sau khi đóng băng đều bị phát hiện. Đồ án có ba sổ: sổ chính 9 mô hình, sổ phụ X1R 3 mô hình và sổ phụ ×2 6 mô hình.
- **Cổng chấm một lần:** chương trình chấm test chỉ mở dữ liệu kiểm thử khi cấu hình cho phép, mô hình có trong sổ, mã băm trạng thái lưu khớp sổ và có tệp cấp phép hợp lệ. Trước khi mở dữ liệu, chương trình tạo một tệp khóa cho cặp (mô hình, điều kiện); nếu tệp khóa đã tồn tại, chương trình từ chối chạy. Điểm số từng mẫu, ngưỡng, kết quả và mã băm được ghi lại để có thể tính lại độc lập.

Trước khi mở cổng, chương trình chấm được kiểm tra tái tạo trên dev-full: điểm số tính lại phải khớp điểm số lúc huấn luyện trong một dung sai đăng ký trước và không được có mẫu nào đổi quyết định. Các thành phần dùng chung giữa huấn luyện, chấm test và chương trình minh họa (tiền xử lý, mô hình, chỉ số) là cùng một mã nguồn, nên kết quả ở ba nơi nhất quán.

<!-- nguồn: docs/decisions.md D032 mục 1, 7; D034; reports/model_registry_v1.md, model_registry_x1r.md, model_registry_scale2.md; reports/gate01.md -->

## 4.9 Kiểm thử và kiểm soát chất lượng

- **Kiểm thử tự động:** bộ kiểm thử đơn vị bao phủ cấu trúc dữ liệu, chia đoạn, chính sách biên độ, chia tập, khử trùng, bộ đọc dữ liệu, LFCC (gồm tính độc lập theo lô), LCNN, XLS-R, chỉ số và bootstrap, trạng thái lưu và tiếp tục chính xác, bộ điều khiển huấn luyện, đóng gói dữ liệu và đối chiếu tương đương, sổ đăng ký mô hình, cổng chấm test, quy trình Kaggle và chương trình minh họa. Lần chạy toàn phần gần nhất (09/12/2026) gồm 639 kiểm thử, 0 lỗi, 2 kiểm thử được bỏ qua có chủ đích.
- **Phân biệt mức bằng chứng:** nhiều kiểm thử dùng dữ liệu tổng hợp hoặc mô hình thu nhỏ; chúng chứng minh logic đúng, không thay cho lượt chạy trên dữ liệu thật. Mọi kết quả nhận dạng trong báo cáo đều đến từ lượt chạy trên dữ liệu thật, có báo cáo lưu kèm.
- **Kiểm tra độc lập:** mỗi kết quả quan trọng được kiểm lại bằng script riêng tính lại từ điểm số gốc, so mã băm bằng mã nguồn chứ không bằng mắt.
- **Quản lý phiên bản:** mã nguồn, cấu hình và báo cáo được quản lý bằng Git; dữ liệu đã xử lý, trạng thái lưu và tệp kết quả lớn nằm ngoài kho mã và được sao lưu riêng kèm mã băm.

<!-- nguồn: .cache/claude_report_edit_20261209/suite.log (Ran 639 tests, OK skipped=2; Claude chạy 09/12/2026) -->

## 4.10 Kết luận chương

Chương này đã trình bày kiến trúc tổng thể và cách cài đặt hệ thống. Mô hình cơ sở B0 dùng LFCC 60 × 401 với LCNN khoảng 0,5 triệu tham số; lỗi LFCC phụ thuộc lô đã được phát hiện, sửa và B0 được huấn luyện lại. Mô hình chính dùng XLS-R 300M với gộp thống kê và bộ phân loại nhỏ, ở hai cấu hình đóng băng (X0) và tinh chỉnh 8 tầng cuối (X1). Ba biến thể X1R, ×2 và X1A mỗi biến thể chỉ thay đổi một yếu tố để trả lời các câu hỏi phụ. Mọi mô hình dùng chung quy tắc huấn luyện và chọn mô hình trên dev-full, được hỗ trợ bởi cơ chế huấn luyện tiếp tục chính xác, sổ đăng ký mô hình và cổng chấm test một lần. Chương tiếp theo trình bày kết quả thực nghiệm.
