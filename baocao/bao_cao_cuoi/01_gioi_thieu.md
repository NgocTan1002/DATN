# CHƯƠNG 1 GIỚI THIỆU

Chương này nêu bối cảnh và tình hình nghiên cứu của bài toán phát hiện tiếng nói giả mạo, mục tiêu và câu hỏi nghiên cứu của đồ án, đối tượng và phạm vi nghiên cứu cùng các cấu hình mô hình được so sánh, phương pháp nghiên cứu, các đóng góp chính và bố cục của báo cáo.

## 1.1 Đặt vấn đề

Các kỹ thuật tổng hợp tiếng nói từ văn bản (text-to-speech, TTS) và chuyển đổi giọng nói (voice conversion, VC) hiện có thể tạo ra tiếng nói rất gần với giọng của một người cụ thể chỉ từ một lượng nhỏ dữ liệu ghi âm. Điều này tạo ra nguy cơ trực tiếp cho các hệ thống dùng giọng nói làm yếu tố xác thực như tổng đài chăm sóc khách hàng, ngân hàng hoặc dịch vụ trực tuyến, đồng thời làm tăng khả năng lừa đảo qua điện thoại bằng giọng nói giả.

Bộ phát hiện giả mạo (spoofing countermeasure, CM) là thành phần đứng trước hoặc song song với hệ thống xác thực người nói tự động (automatic speaker verification, ASV). Nhiệm vụ của CM là nhận một đoạn tiếng nói và quyết định đó là tiếng nói thật (bonafide) hay tiếng nói giả mạo (spoof). Bài toán này được cộng đồng nghiên cứu quan tâm rộng rãi qua chuỗi thử thách ASVspoof [@asvspoof2019], [@asvspoof2021].

Phần lớn dữ liệu và nghiên cứu công khai về chống giả mạo tập trung vào tiếng Anh. Tiếng Việt là ngôn ngữ có thanh điệu, với đặc điểm ngữ âm khác tiếng Anh, nên kết quả trên dữ liệu tiếng Anh không đương nhiên chuyển sang tiếng Việt. VSASV [@vsasv] là một trong số ít bộ dữ liệu công khai được thiết kế cho xác thực người nói có xét đến giả mạo trên tiếng Việt. Việc đánh giá có hệ thống các phương pháp phát hiện giả mạo phổ biến trên dữ liệu này, theo một giao thức kiểm soát được rò rỉ dữ liệu, vì vậy có giá trị cả về học thuật lẫn thực tiễn.

## 1.2 Tình hình nghiên cứu

Các hệ thống phát hiện giả mạo truyền thống gồm hai phần: bộ trích xuất đặc trưng thủ công và bộ phân loại. Hệ số cepstral theo thang tần số tuyến tính (LFCC) được chứng minh hiệu quả cho phát hiện tiếng nói tổng hợp vì giữ được độ phân giải ở dải tần cao, nơi thường còn dấu vết của quá trình sinh tiếng nói [@sahidullah2015]. Kết hợp LFCC với mạng tích chập nhẹ (LCNN) dùng cơ chế Max-Feature-Map [@lightcnn] là một trong các hệ thống cơ sở mạnh tại ASVspoof 2019 [@lavrentyeva2019], và được dùng làm mô hình cơ sở trong nhiều nghiên cứu sau đó. Các kiến trúc mới hơn như AASIST [@aasist] học trực tiếp trên dạng sóng với cơ chế chú ý đồ thị phổ–thời gian.

Hướng tiếp cận thứ hai dùng mô hình biểu diễn tiếng nói học tự giám sát (self-supervised learning, SSL) làm bộ trích xuất đặc trưng. wav2vec 2.0 [@wav2vec2] học biểu diễn từ dạng sóng chưa gán nhãn; XLS-R [@xlsr] mở rộng ý tưởng này với dữ liệu khoảng 436 nghìn giờ thuộc 128 ngôn ngữ. Các nghiên cứu của Tak và cộng sự [@tak2022] và của Wang và Yamagishi [@wang2022ssl] cho thấy dùng mô hình SSL làm phần đầu và tinh chỉnh cùng bộ phân loại giúp giảm đáng kể tỷ lệ lỗi so với đặc trưng thủ công, đặc biệt trên các kiểu tấn công chưa thấy khi huấn luyện. Do XLS-R được tiền huấn luyện trên dữ liệu đa ngôn ngữ, mô hình này là ứng viên phù hợp cho tiếng Việt, nơi dữ liệu gán nhãn giả mạo còn hạn chế.

Một vấn đề được chú ý gần đây là mô hình có thể học "đường tắt" (shortcut learning) [@geirhos2020]: dựa vào các đặc điểm ngẫu nhiên gắn với nhãn trong dữ liệu, như độ dài khoảng lặng [@muller2021], tần số lấy mẫu gốc hoặc biên độ, thay vì dấu vết thực sự của quá trình giả mạo. Khi đó tỷ lệ lỗi trên tập thử cùng phân bố rất thấp nhưng không phản ánh khả năng hoạt động trong thực tế. Với một bộ dữ liệu mới như VSASV, việc kiểm tra các đường tắt này là cần thiết trước khi diễn giải kết quả.

<!-- CẦN KIỂM: con số "436 nghìn giờ, 128 ngôn ngữ" lấy từ bài báo XLS-R [@xlsr]; đối chiếu lại bản gốc trước khi nộp. -->

## 1.3 Mục tiêu và câu hỏi nghiên cứu

Mục tiêu tổng quát của đồ án là xây dựng và đánh giá một hệ thống phân loại nhị phân bonafide/spoof cho tiếng nói tiếng Việt dựa trên XLS-R, theo một quy trình có thể tái lập và kiểm soát được rò rỉ dữ liệu. Đồ án trả lời hai câu hỏi nghiên cứu chính:

- **RQ1.** XLS-R kết hợp bộ phân loại nhị phân có đạt tỷ lệ lỗi bằng nhau (EER) thấp hơn mô hình cơ sở LFCC–LCNN trên cùng một giao thức dữ liệu hay không?
- **RQ2.** Tinh chỉnh từng phần XLS-R (mở một số tầng cuối của bộ mã hóa) có cải thiện kết quả so với đóng băng toàn bộ bộ mã hóa hay không, và chi phí tính toán tăng bao nhiêu?

Bên cạnh đó, đồ án xem xét hai câu hỏi phụ nhằm diễn giải đúng kết quả:

- **SQ1.** Mô hình có dựa vào đường tắt từ tần số lấy mẫu gốc của dữ liệu hay không, và mức phụ thuộc khác nhau thế nào giữa LFCC–LCNN và XLS-R?
- **SQ2.** Khi gấp đôi lượng dữ liệu huấn luyện, EER thay đổi thế nào với từng loại mô hình?

## 1.4 Đối tượng và phạm vi nghiên cứu

Đối tượng nghiên cứu là bài toán phát hiện tiếng nói giả mạo tiếng Việt ở mức một đoạn phát ngôn, trên bản phát hành công khai của VSASV trên Hugging Face [@vsasv_hf]. Phạm vi cụ thể như sau.

- **Nhãn:** bài toán nhị phân, 0 = bonafide, 1 = spoof. Ba loại tấn công trong dữ liệu gồm chuyển đổi giọng nói (VC), nhiễu đối kháng (adversarial perturbation, AP) và phát lại (replay) đều được gộp thành spoof; loại phát ngôn chỉ dùng để thống kê và phân tích lỗi.
- **Chia tập và chuẩn âm thanh:** ba tập huấn luyện, phát triển (dev) và kiểm thử (test) tách rời theo người nói (speaker-disjoint), hạt giống ngẫu nhiên 2026; âm thanh được đưa về mono, 16 kHz, đoạn 4 giây.
- **Mô hình:** mô hình cơ sở B0 (LFCC–LCNN); X0 (XLS-R 300M đóng băng bộ mã hóa, chỉ huấn luyện bộ phân loại); X1 (XLS-R tinh chỉnh từng phần, mở 8 tầng Transformer cuối). Mỗi mô hình được huấn luyện với ba hạt giống 2026, 2027 và 2028.
- **Thí nghiệm bổ sung:** biến thể X1R huấn luyện trên âm thanh đã lọc thông thấp 7 kHz để đo mức phụ thuộc vào dải tần cao; thí nghiệm gấp đôi dữ liệu huấn luyện cho B0 và X1; biến thể X1A có tăng cường khoảng lặng và nhiễu nền (thí nghiệm khám phá, chỉ trên dev); phép thử định tính trên dữ liệu tự thu ngoài phân bố.
- **Chỉ số:** EER là chỉ số chính, kèm diện tích dưới đường cong ROC (ROC-AUC), macro-F1, tỷ lệ báo nhầm và bỏ sót tại ngưỡng chọn trên dev, và khoảng tin cậy bootstrap theo người nói.
- **Sản phẩm:** mã nguồn huấn luyện và đánh giá, các báo cáo kết quả có thể kiểm lại, và một chương trình minh họa chạy ngoại tuyến (giao diện web và dòng lệnh).

**Ký hiệu các cấu hình.** Trong toàn báo cáo, các mô hình được gọi bằng ký hiệu ngắn theo quy ước sau. Chữ cái đầu chỉ loại mô hình: B là mô hình cơ sở LFCC–LCNN, X là mô hình dựa trên XLS-R 300M. Chữ số chỉ cách huấn luyện phần XLS-R: 0 là giữ nguyên (đóng băng) toàn bộ bộ mã hóa và chỉ huấn luyện bộ phân loại, 1 là tinh chỉnh từng phần, tức mở 8 tầng Transformer cuối để cập nhật cùng bộ phân loại. Các hậu tố đánh dấu biến thể: "v2" là B0 huấn luyện lại sau khi sửa lỗi tính đặc trưng LFCC (mục 4.2.2), "×2" là huấn luyện trên tập dữ liệu gấp đôi, X1R là X1 với đầu vào lọc thông thấp 7 kHz, X1A là X1 có tăng cường dữ liệu. Bảng 1.1 tóm tắt các cấu hình; chi tiết ở Chương 4.

Bảng 1.1 Các cấu hình mô hình và ký hiệu

| Ký hiệu | Mô hình và cách huấn luyện | Dữ liệu huấn luyện | Vai trò trong đồ án | Chi tiết |
|---|---|---|---|---|
| B0 (B0 v2) | LFCC–LCNN, huấn luyện toàn bộ mạng (khoảng 0,5 triệu tham số) | 15.885 mẫu | Mô hình cơ sở | Mục 4.2 |
| X0 | XLS-R 300M giữ nguyên, chỉ huấn luyện bộ phân loại (262.401 tham số) | 15.885 mẫu | Chiến lược đóng băng | Mục 4.3 |
| X1 | XLS-R 300M mở 8 tầng Transformer cuối cùng bộ phân loại (khoảng 101 triệu tham số), tốc độ học bộ mã hóa 3·10⁻⁵ | 15.885 mẫu | Tinh chỉnh từng phần, mô hình chính | Mục 4.3 |
| X1R | Như X1, đầu vào lọc thông thấp 7 kHz | 15.885 mẫu | Đo mức phụ thuộc vào dải tần cao | Mục 4.4.1 |
| B0 v2 ×2, X1 ×2 | Như B0 v2 và X1, dữ liệu huấn luyện gấp đôi | 31.770 mẫu | Ảnh hưởng của quy mô dữ liệu | Mục 4.4.2 |
| X1A | Như X1, thêm tăng cường khoảng lặng và nhiễu nền khi huấn luyện | 15.885 mẫu | Thí nghiệm khám phá, chỉ đánh giá trên dev | Mục 4.4.3 |

<!-- nguồn: Bảng 4.3, Bảng 4.5 (04_phuong_phap.md); reports/xlsr_t14_cuda_benchmark.md; B0 498.113 tham số (Bảng 4.1) -->

Ngoài phạm vi đồ án: phân loại kiểu tấn công, nhận dạng hoặc xác thực người nói, huấn luyện mô hình nền từ đầu, xây dựng mô hình sinh giọng nói, tinh chỉnh toàn bộ XLS-R và các kiến trúc như AASIST.

**Giới hạn về dữ liệu.** Bản phát hành công khai khác đáng kể so với dữ liệu mô tả trong bài báo VSASV: tổng số mẫu chỉ bằng 65,13% so với bài báo, và số mẫu replay chỉ bằng 1,32% (760 so với 57.571 mẫu). Vì vậy mọi kết luận của đồ án chỉ áp dụng cho bản phát hành này. Đồ án không tuyên bố tái lập giao thức chính thức của VSASV hay đánh giá trên các bộ sinh tiếng nói chưa thấy (unseen TTS engines). Kết quả về replay chỉ mang tính mô tả do số mẫu quá ít.

<!-- nguồn: reports/vsasv_snapshot_verification.md (mục "Đối chiếu với bài báo"); D003, D015 -->

## 1.5 Phương pháp nghiên cứu

Đồ án kết hợp nghiên cứu tài liệu và thực nghiệm có kiểm soát.

- **Nghiên cứu tài liệu:** khảo sát bài toán chống giả mạo, đặc trưng âm học, mô hình biểu diễn học tự giám sát và các phương pháp tinh chỉnh.
- **Thực nghiệm có kiểm soát:** mọi mô hình dùng cùng tập huấn luyện, cùng tiền xử lý và cùng quy tắc chọn trạng thái lưu và ngưỡng trên tập dev; mỗi cấu hình chạy ba hạt giống, kết quả báo cáo dạng trung bình ± độ lệch chuẩn mẫu.
- **Đăng ký trước:** giao thức chấm tập test, danh sách mô hình và các tiêu chí kiểm tra quan trọng được ghi lại trước khi biết kết quả. Tập test chỉ được chấm một lần, sau khi toàn bộ mô hình đã được đăng ký; mỗi lượt chấm được khóa bằng tệp cấp phép riêng.
- **Kiểm tra tính hợp lệ:** kiểm tra rò rỉ người nói và nội dung giữa các tập, phân tích phổ dải cao, phép can thiệp băng tần lúc chấm, phép thử đường tắt về khoảng lặng và nhiễu nền.
- **Kỹ thuật phần mềm phục vụ tái lập:** kiểm thử tự động; mã băm SHA-256 kiểm tra toàn vẹn dữ liệu, cấu hình, trạng thái lưu mô hình và mã nguồn; cơ chế huấn luyện có thể tiếp tục chính xác sau gián đoạn trên GPU đám mây (Kaggle, Google Colab).
- **Lưu trữ mã nguồn:** kho GitHub của đồ án tại <https://github.com/NgocTan1002/DATN>.

## 1.6 Đóng góp của đồ án

Đồ án không đề xuất kiến trúc học sâu mới. Các đóng góp chính gồm:

1. **Một đánh giá có hệ thống** LFCC–LCNN và XLS-R (đóng băng và tinh chỉnh từng phần) cho phát hiện tiếng nói giả mạo tiếng Việt trên cùng một giao thức, mỗi cấu hình ba hạt giống, chấm tập test một lần theo giao thức đăng ký trước. Trên tập test (30.698 mẫu, 171 người nói, ngưỡng cố định từ dev), EER trung bình là 9,99% ± 0,90 điểm % với B0, 3,78% ± 0,08 với X0 và 0,95% ± 0,10 với X1; hiệu EER ghép cặp theo người nói của B0 − X1 và X0 − X1 có khoảng tin cậy 95% không chứa 0 ở cả ba hạt giống.
2. **Một giao thức dữ liệu** tách người nói, có khử trùng nội dung và kiểm tra rò rỉ, trên bản phát hành công khai của VSASV, cùng tập đánh giá mở rộng và dữ liệu dạng sóng đóng gói đã đối chiếu với dữ liệu gốc.
3. **Phân tích minh bạch các vấn đề của dữ liệu và nguy cơ đường tắt.** Đồ án chỉ ra toàn bộ mẫu VC có tần số lấy mẫu gốc khác các nhóm còn lại, và đo được B0 phụ thuộc mạnh vào dải tần cao (EER test của B0 tăng từ 9,99% lên 17,93% khi lọc thông thấp 7 kHz) trong khi X1 gần như không đổi (0,95% và 1,03%). Ngược lại, phép thử cắt khoảng lặng hai đầu và thêm nhiễu nền cho thấy X1 vẫn có mức phụ thuộc trung bình vào các đặc điểm này, và mức phụ thuộc tăng lên mạnh ở X1 huấn luyện gấp đôi dữ liệu; đây được nêu rõ như một giới hạn của mô hình.
4. **Kết quả về quy mô dữ liệu:** gấp đôi dữ liệu huấn luyện giảm EER test trung bình của X1 từ 0,95% xuống 0,49% và của B0 từ 9,99% xuống 6,28%.
5. **Một chương trình minh họa** chạy ngoại tuyến, dùng mô hình chọn theo dev, cho kết quả khớp với quy trình đánh giá chính thức.

<!-- nguồn: reports/test_results_v1.md mục 2 (TB ± SD), mục 3 (171 người nói), mục 4 (CI ghép cặp D032), mục 5 (band-limit); reports/shortcut_probe_sc02.md, reports/shortcut_probe_sc02_scale2.md; reports/demo_parity.md -->
<!-- nguồn mục 3: reports/shortcut_probe_sc02.md ("Mức tổng": B0 mạnh, X1 trung bình), reports/shortcut_probe_sc02_scale2.md (×2 mạnh). SC-02 chấm trên tập con dev, không phải test. -->

## 1.7 Bố cục báo cáo

Ngoài phần mở đầu, kết luận, tài liệu tham khảo và phụ lục, báo cáo gồm sáu chương:

- **Chương 1 – Giới thiệu:** đặt vấn đề, mục tiêu, phạm vi, phương pháp và đóng góp.
- **Chương 2 – Cơ sở lý thuyết:** bài toán phát hiện giả mạo, đặc trưng LFCC, mạng LCNN, học biểu diễn tự giám sát wav2vec 2.0 và XLS-R, tinh chỉnh từng phần, chỉ số đánh giá và vấn đề học đường tắt.
- **Chương 3 – Dữ liệu và giao thức thực nghiệm:** bản phát hành VSASV, chia tập theo người nói, khử trùng nội dung, tiền xử lý âm thanh và nguyên tắc sử dụng tập test.
- **Chương 4 – Phương pháp và cài đặt hệ thống:** kiến trúc B0, X0, X1 và các biến thể, cấu hình huấn luyện, hạ tầng tính toán và kiểm soát chất lượng.
- **Chương 5 – Kết quả và phân tích:** kết quả trên dev và test, so sánh ghép cặp, ảnh hưởng của quy mô dữ liệu, phân tích lỗi, phân tích đường tắt và kiểm tra tính hợp lệ.
- **Chương 6 – Chương trình minh họa:** thiết kế, cách sử dụng và kiểm tra tương đương với quy trình đánh giá.
