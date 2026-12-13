# CHƯƠNG 5 KẾT QUẢ VÀ PHÂN TÍCH

Chương này trình bày kết quả thực nghiệm theo trình tự thời gian của giao thức: các thí nghiệm sơ bộ với mô hình cơ sở, kết quả trên tập phát triển mở rộng (dev-full) dùng để chọn mô hình, kết quả chấm một lần trên tập kiểm thử mở rộng (test-full), câu trả lời cho các câu hỏi nghiên cứu, ảnh hưởng của quy mô dữ liệu, phân tích lỗi, phân tích đường tắt, các kiểm tra tính hợp lệ và phép thử ngoài phân bố.

## 5.1 Thiết lập chung và cách đọc kết quả

- **Dữ liệu:** huấn luyện trên 15.885 mẫu (57 phân mảnh) hoặc 31.770 mẫu (89 phân mảnh) ở thí nghiệm ×2; chọn mô hình trên dev-full 38.777 mẫu (186 phân mảnh, 172 người nói); đánh giá cuối trên test-full 30.698 mẫu (162 phân mảnh, 171 người nói).
- **Trung bình ± độ lệch chuẩn:** trừ khi ghi khác, kết quả là trung bình ± độ lệch chuẩn mẫu (mẫu số $n-1$) qua ba hạt giống huấn luyện 2026, 2027, 2028; độ lệch chuẩn tính bằng điểm phần trăm (điểm %). Độ lệch chuẩn này đo dao động do huấn luyện, khác với khoảng tin cậy bootstrap theo người nói (mục 2.9.4).
- **Ngưỡng:** FPR, FNR và macro-F1 trên test-full tính tại ngưỡng chọn trên dev-full của từng mô hình, không chọn lại trên test.
- **Nhóm replay:** chỉ có 120 mẫu của 3 người nói ở mỗi tập, nên chỉ báo cáo để mô tả, không dùng để kết luận.
- **Kết quả hậu nghiệm:** các phân tích ở mục 5.7, 5.8.3 và 5.8.4 được thực hiện sau khi đã mở kết quả test; chúng chỉ mô tả và không được dùng để thay đổi mô hình, ngưỡng hay giao thức.

## 5.2 Thí nghiệm sơ bộ với mô hình cơ sở

Các thí nghiệm trong mục này được thực hiện ở giai đoạn đầu, trên tập phát triển cũ 4.115 mẫu, với mô hình cơ sở còn mang lỗi LFCC phụ thuộc lô (mục 4.2.2). Chúng chỉ được dùng để ra quyết định thiết kế và giải thích lý do huấn luyện lại; không phải kết quả chính thức.

### 5.2.1 Chọn chính sách biên độ

Ba lượt huấn luyện B0 chỉ khác nhau ở chính sách biên độ, cùng hạt giống 2026, cùng ngân sách 896 bước tối ưu (chưa hết một epoch), đánh giá đủ 4.115 mẫu phát triển (Bảng 5.1).

Bảng 5.1 So sánh ba chính sách biên độ trên tập phát triển cũ (thí nghiệm sơ bộ)

| Chính sách | Hàm mất mát dev | EER (%) | ROC-AUC | Macro-F1 (%) |
|---|---:|---:|---:|---:|
| Giữ nguyên | 0,4011 | 10,04 | 0,9715 | 89,36 |
| Chuẩn hóa theo đỉnh | 0,3268 | 9,12 | 0,9701 | 90,33 |
| Chuẩn hóa theo RMS | 0,3769 | 11,55 | 0,9569 | 87,79 |

<!-- nguồn: reports/b0_pilot_amplitude_comparison.md; CI [−3,1; +3,3] trong docs/decisions.md D026 Lý do -->

Theo quy tắc đã khóa trước (chọn theo EER dev), chuẩn hóa theo đỉnh được chọn. Tuy nhiên khoảng tin cậy 95% theo người nói của hiệu EER giữa giữ nguyên và chuẩn hóa theo đỉnh là [−3,1; +3,3] điểm %, tức khác biệt không vượt mức dao động do người nói. Chuẩn hóa theo đỉnh là lựa chọn vận hành theo quy tắc, không phải bằng chứng rằng chính sách này vượt trội. Phép đo tài nguyên trong thí nghiệm này cũng cho thấy đọc dữ liệu Parquet chiếm gần như toàn bộ thời gian huấn luyện, dẫn tới quyết định đóng gói dữ liệu (mục 3.8).

### 5.2.2 Ảnh hưởng của lỗi LFCC phụ thuộc lô

Trạng thái lưu tốt nhất của B0 cũ được chấm lại trên 4.115 mẫu phát triển theo hai cách: theo lô 8 như khi huấn luyện, và riêng từng mẫu bằng LFCC đã sửa. Ở mức toàn tập, EER thay đổi nhỏ (8,33% → 8,40%; hiệu +0,066 điểm %, khoảng tin cậy 95% theo người nói [−0,436; +1,634]). Nhưng ở mức từng mẫu, 896 mẫu có điểm số thay đổi hơn 10⁻⁴, thay đổi lớn nhất 0,946 trên thang xác suất, và 31 mẫu bị đảo quyết định tại ngưỡng cũ. Như vậy lỗi không vô hại ở mức từng tệp, vốn là mức chương trình minh họa hoạt động. Vì mô hình cũ đã học trên đặc trưng sai, đồ án chọn huấn luyện lại toàn bộ B0 (B0 v2) thay vì chỉ sửa ở bước đánh giá.

<!-- nguồn: reports/lfcc_batch_effect.md -->

## 5.3 Kết quả trên tập phát triển mở rộng

### 5.3.1 Mô hình cơ sở B0 v2

Bảng 5.2 trình bày EER của B0 v2 theo epoch. Ở cả ba hạt giống, EER tốt nhất đạt ở epoch 3; epoch 4 và 5 không cải thiện nên huấn luyện dừng sớm sau epoch 5.

Bảng 5.2 EER của B0 v2 trên dev-full theo epoch

| Hạt giống | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | ROC-AUC | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026 | 13,91% | 10,81% | **8,23%** | 11,38% | 8,98% | 0,973 | 91,23% |
| 2027 | 13,03% | 10,67% | **8,26%** | 9,91% | 10,27% | 0,973 | 91,20% |
| 2028 | 13,96% | 13,34% | **7,93%** | 8,20% | 10,01% | 0,976 | 91,55% |
| TB ± SD | | | **8,14% ± 0,18** | | | 0,974 ± 0,002 | 91,33% ± 0,19 |

<!-- nguồn: reports/b0_v2_summary.md; số EER chính xác: 8,225567 / 8,263624 / 7,928768; TB 8,139320 ± 0,183333 -->

![Hình 5.1 Diễn biến EER của B0 v2 theo epoch trên dev-full](../../docs/figures/hinh_4_1_b0_v2_eer_theo_epoch.png)

EER dao động mạnh giữa các epoch liền kề của cùng một hạt giống (ví dụ hạt giống 2026 tăng từ 8,23% lên 11,38% rồi giảm xuống 8,98%), lớn hơn nhiều so với độ lệch chuẩn qua hạt giống. Do trạng thái tốt nhất được chọn bằng chính dev-full, EER trên dev-full có thể lạc quan so với dữ liệu mới.

Bảng 5.3 EER của B0 v2 theo loại tấn công trên dev-full (mỗi nhóm dùng chung tập bonafide)

| Nhóm spoof | Số mẫu | Hạt giống 2026 | 2027 | 2028 | TB ± SD |
|---|---:|---:|---:|---:|---:|
| VC | 12.253 | 11,51% | 11,17% | 11,47% | 11,38% ± 0,19 |
| AP | 12.253 | 2,68% | 2,52% | 1,69% | 2,29% ± 0,53 |
| Replay (mô tả) | 120 | 5,51% | 11,24% | 10,83% | 9,19% ± 3,19 |

<!-- nguồn: reports/b0_v2_dev_analysis.md -->

![Hình 5.2 EER của B0 v2 theo loại tấn công trên dev-full](../../docs/figures/hinh_4_2_b0_v2_eer_theo_kieu_tan_cong.png)

VC là nhóm khó nhất với B0, trong khi AP được phát hiện gần như hoàn toàn. Mức dễ của AP cần đọc cùng phân tích phổ ở mục 5.8.1: nhóm AP có năng lượng dải cao lớn hơn hẳn bonafide.

### 5.3.2 Chọn cấu hình X1

Bảng 5.4 trình bày các cấu hình XLS-R thử với hạt giống 2026 theo thứ tự đã đăng ký trước (mục 4.3.4).

Bảng 5.4 Các cấu hình XLS-R thử với hạt giống 2026 trên dev-full

| Cấu hình | Epoch tốt nhất | Kết thúc | EER dev-full |
|---|---:|---|---:|
| X0 (chỉ bộ phân loại) | 10 | Chạm trần 10 epoch | 4,20% |
| X1, 2 tầng, lr 10⁻⁵ | 9 | Chạm trần 10 epoch | 2,46% |
| X1, 4 tầng, lr 10⁻⁵ | 5 | Dừng sớm | 1,08% |
| X1, 8 tầng, lr 10⁻⁵ | 2 | Dừng sớm | 0,88% |
| **X1, 8 tầng, lr 3·10⁻⁵** | 2 | Dừng sớm | **0,82%** |

<!-- nguồn: docs/progress-report.md dòng ~742 (bảng chọn cấu hình); EER X0/X1 cuối seed 2026 khớp docs/current_state.md. CẦN KIỂM: report gốc của X1-L2/L4/L8-lr1e-5 không còn trong kaggle_outputs/ cục bộ — đối chiếu bản trên Drive (gdrive:DoAnTTNT_backup/kaggle_outputs) trước khi nộp. -->

EER giảm đều khi mở thêm tầng, và cấu hình tốt nhất nằm ở biên lưới (8 tầng), nên chưa biết mở thêm tầng có tốt hơn hay không. Cấu hình X1 cuối là 8 tầng với tốc độ học bộ mã hóa 3·10⁻⁵. Tiêu chí nâng trần epoch đăng ký trước không bị kích hoạt vì cấu hình thắng đạt tốt nhất ở epoch 2.

### 5.3.3 Kết quả ba hạt giống của các mô hình

Bảng 5.5 Kết quả trên dev-full của các mô hình được đăng ký chấm test

| Mô hình | Hạt giống 2026 | 2027 | 2028 | TB ± SD | Epoch tốt nhất |
|---|---:|---:|---:|---:|---|
| B0 v2 | 8,23% | 8,26% | 7,93% | 8,14% ± 0,18 | 3, 3, 3 |
| X0 | 4,20% | 4,30% | 4,79% | 4,43% ± 0,32 | 10, 10, 10 |
| X1 | 0,82% | 0,84% | 0,67% | 0,77% ± 0,09 | 2, 8, 5 |
| X1R (lọc 7 kHz) | 0,86% | 0,92% | 0,92% | 0,90% ± 0,04 | 8, 6, 6 |
| B0 v2 ×2 | 9,02% | 7,77% | 8,29% | 8,36% ± 0,63 | 1, 5, 4 |
| X1 ×2 | 0,30% | 0,24% | 0,40% | 0,31% ± 0,08 | 6, 6, 2 |

<!-- nguồn: docs/current_state.md "Kết quả hiện hành"; reports/test_results_v1.md mục 1 (cột EER dev); reports/model_registry_scale2.json (best_epoch B0 ×2: 1/5/4); W/reports/xlsr_x1s06b_s3_output.md (best epoch 6/6/2) -->

Có ba điểm cần lưu ý. Thứ nhất, **X0 chưa hội tụ** ở trần 10 epoch: EER giảm ở mọi epoch và đạt tốt nhất đúng ở epoch 10 ở cả ba hạt giống, nên EER của X0 có thể còn giảm và khoảng cách giữa X1 với X0 có thể bị phóng đại. Tiêu chí nâng trần chỉ áp dụng cho X1 theo đăng ký trước. Thứ hai, EER của X1 dao động giữa các epoch cỡ 0,4–0,5 điểm %, lớn hơn độ lệch chuẩn qua hạt giống, nên việc chọn epoch trên dev-full làm EER dev lạc quan. Thứ ba, ở dev-full, gấp đôi dữ liệu cải thiện rõ X1 (0,77% → 0,31%) nhưng không cải thiện B0 (8,14% → 8,36%, độ lệch chuẩn tăng lên 0,63 điểm %). Kết quả trên test-full ở mục 5.6 cho thấy bức tranh khác với B0.

### 5.3.4 Chi phí tính toán

Chi phí XLS-R được đo trước khi huấn luyện trên một GPU Tesla T4 với lô 16 (Bảng 5.6). Đây là phép đo và chiếu chi phí từ 30 bước đo, không phải kết quả nhận dạng.

Bảng 5.6 Chi phí XLS-R trên một GPU Tesla T4, lô 16

| Cấu hình | Giờ/epoch huấn luyện | Giờ/lượt dev-full | Bộ nhớ GPU dành riêng (GiB) | Tham số cập nhật |
|---|---:|---:|---:|---:|
| X0 | 0,24 | 0,65 | 2,38 | 262.401 |
| X1, 2 tầng | 0,28 | 0,67 | 2,78 | 25.454.849 |
| X1, 4 tầng | 0,31 | 0,67 | 3,17 | 50.647.297 |
| X1, 8 tầng | 0,39 | 0,66 | 3,96 | 101.032.193 |

<!-- nguồn: reports/xlsr_t14_cuda_benchmark.md (batch 16; VRAM reserved byte / 2^30) -->

So với X0, X1 mở 8 tầng tốn thêm khoảng 63% thời gian huấn luyện mỗi epoch (0,24 → 0,39 giờ) và khoảng 66% bộ nhớ GPU (2,38 → 3,96 GiB). Một lượt đánh giá dev-full tốn khoảng 0,65 giờ, nhiều hơn một epoch huấn luyện, nên tổng chi phí chủ yếu tỷ lệ với số epoch. Tổng chi phí mỗi lượt phụ thuộc số epoch thực chạy: X0 luôn chạy đủ 10 epoch, còn X1 dừng sớm sau 4–10 epoch, nên tổng chi phí của hai cấu hình cùng bậc độ lớn. Khi suy luận, hai cấu hình có cùng chi phí vì đều chạy toàn bộ XLS-R. B0 v2 chạy được trên CPU với khoảng 0,5 triệu tham số, rẻ hơn XLS-R vài bậc độ lớn.

## 5.4 Kết quả trên tập kiểm thử

Cổng chấm test được mở ngày 30/11/2026 và toàn bộ 18 mô hình được chấm trong 36 lượt, mỗi lượt đủ 30.698 mẫu. Mỗi lượt có tệp khóa riêng và không có lượt nào được chấm lại.

### 5.4.1 Kết quả tổng hợp

Bảng 5.7 Kết quả trên test-full (TB ± SD qua 3 hạt giống; ngưỡng cố định từ dev-full)

| Mô hình | EER test | EER dev | ROC-AUC | Macro-F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| B0 v2 | 9,99% ± 0,90 | 8,14% ± 0,18 | 0,9687 | 0,8963 | 4,55% | 16,42% |
| X0 | 3,78% ± 0,08 | 4,43% ± 0,32 | 0,9935 | 0,9624 | 2,70% | 4,89% |
| X1 | **0,95% ± 0,10** | 0,77% ± 0,09 | 0,9989 | 0,9901 | 1,13% | 0,85% |
| X1R (lọc 7 kHz) | 0,89% ± 0,13 | 0,90% ± 0,04 | 0,9978 | 0,9907 | 0,82% | 1,04% |
| B0 v2 ×2 | 6,28% ± 1,39 | 8,36% ± 0,63 | 0,9804 | 0,9363 | 4,37% | 8,46% |
| X1 ×2 | **0,49% ± 0,04** | 0,31% ± 0,08 | 0,9998 | 0,9947 | 0,40% | 0,66% |

<!-- nguồn: reports/test_results_v1.md mục 2 (12 nhóm, hàng original; X1R hàng lowpass_7k) -->

Thứ tự các mô hình trên test-full trùng với thứ tự trên dev-full: B0 v2 có EER cao nhất, X0 ở giữa và X1 thấp nhất, thấp hơn B0 khoảng 10 lần và X0 khoảng 4 lần. ROC-AUC của X1 đạt 0,9989 và macro-F1 đạt 0,9901. Mô hình tốt nhất là X1 huấn luyện gấp đôi dữ liệu với EER 0,49%.

### 5.4.2 Khoảng tin cậy theo người nói

Khoảng tin cậy 95% bootstrap theo người nói (171 người nói, 1.000 lần lặp) của từng hệ thống khá rộng, phản ánh việc lỗi tập trung ở một số người nói (mục 5.7.2). Với B0 v2, khoảng tin cậy của ba hạt giống nằm trong khoảng 6,3%–15,0%; với X0 là 1,8%–7,5%; với X1 là 0,31%–2,10%; với X1 ×2 là 0,12%–1,13%. Khoảng tin cậy riêng của các hệ thống liền kề đều chồng lấn một phần (ví dụ cận trên của X1 là 2,10% trong khi cận dưới của X0 là 1,84%), và của X1 với X1 ×2 chồng lấn đáng kể. Vì hai hệ thống được chấm trên cùng người nói nên lỗi của chúng tương quan; so sánh ghép cặp (mục 5.4.3) phù hợp hơn so khoảng tin cậy riêng lẻ.

<!-- nguồn: reports/test_results_v1.md mục 3 (min/max cận dưới và cận trên qua 3 seed của mỗi hệ thống) -->

### 5.4.3 So sánh ghép cặp theo người nói

Bảng 5.8 Hiệu EER ghép cặp theo người nói trên test-full (điểm %; giá trị dương nghĩa là hệ thống thứ hai tốt hơn)

| So sánh | Hạt giống 2026 | 2027 | 2028 | TB ± SD của hiệu | CI 95% không chứa 0 |
|---|---|---|---|---:|---|
| B0 v2 − X1 | +9,85 [5,21; 13,87] | +7,98 [5,35; 13,18] | +9,28 [5,92; 14,00] | +9,04 ± 0,96 | 3/3 |
| X0 − X1 | +2,81 [1,33; 5,97] | +2,67 [1,33; 5,52] | +3,01 [1,45; 6,03] | +2,83 ± 0,17 | 3/3 |
| X1R (lọc) − X1 (gốc) | −0,19 [−0,53; 0,28] | −0,16 [−0,56; 0,30] | +0,17 [−0,07; 0,64] | −0,06 ± 0,20 | 0/3 |
| X1R (lọc) − X1 (lọc lúc chấm) | −0,17 [−0,53; 0,49] | −0,28 [−0,72; 0,24] | +0,03 [−0,20; 0,56] | −0,14 ± 0,16 | 0/3 |
| B0 v2 ×1 − ×2 | +3,38 [−0,23; 5,65] | +4,30 [1,35; 6,48] | +3,45 [0,47; 5,62] | +3,71 ± 0,51 | 2/3 |
| X1 ×1 − ×2 | +0,41 [−0,07; 1,15] | +0,57 [0,15; 1,11] | +0,39 [0,14; 0,74] | +0,46 ± 0,10 | 2/3 |

<!-- nguồn: reports/test_results_v1.md mục 4 (18 phép paired_speaker_bootstrap, 1.000 lần, seed 2026) và "Tóm tắt hiệu theo nhóm" -->

Hai so sánh chính được đăng ký trước (B0 − X1 và X0 − X1) đều có khoảng tin cậy không chứa 0 ở cả ba hạt giống. Hai so sánh về X1R có khoảng tin cậy chứa 0 ở cả ba hạt giống: không phát hiện khác biệt giữa X1R và X1. Hai so sánh về quy mô dữ liệu có khoảng tin cậy không chứa 0 ở hai trên ba hạt giống; ở hạt giống còn lại (2026), cận dưới chỉ hơi âm. Các phép so sánh không được hiệu chỉnh cho so sánh nhiều lần.

### 5.4.4 Ngưỡng chọn trên dev khi áp dụng lên test

Tại ngưỡng chọn trên dev-full, X1 có FPR 1,13% và FNR 0,85% trên test-full, gần cân bằng như tại điểm EER; ngưỡng của X1 chuyển tốt sang dữ liệu mới. Ngược lại, B0 v2 có FPR 4,55% nhưng FNR 16,42%: ngưỡng chọn trên dev bỏ sót nhiều mẫu giả mạo trên test, chủ yếu là VC (tỷ lệ bỏ sót VC 33,03%, mục 5.7.1). X0 nằm giữa với FPR 2,70% và FNR 4,89%. Trong ứng dụng thực tế, nơi ngưỡng phải chọn trước, độ ổn định của ngưỡng này quan trọng không kém EER.

### 5.4.5 So sánh dev-full và test-full

EER trên test-full của X1 cao hơn dev-full khoảng 0,18 điểm % (0,77% → 0,95%), phù hợp với dự đoán rằng dev-full lạc quan do được dùng để chọn cấu hình và epoch; mức tăng nhỏ so với khoảng cách giữa các mô hình. B0 v2 tăng 1,85 điểm % (8,14% → 9,99%). Ngược lại, X0 và B0 v2 ×2 có EER test thấp hơn dev. Khác biệt dev–test vì vậy không chỉ do chọn lọc mà còn do thành phần hai tập khác nhau: test-full có tỷ lệ bonafide cao hơn (15.856/30.698 so với 14.151/38.777) và nhóm VC, AP đến từ 21 người nói khác hoàn toàn với 22 người nói của dev-full, nên chỉ số theo loại tấn công chịu ảnh hưởng mạnh của từng người nói.

<!-- nguồn: reports/test_results_v1.md mục 2; reports/closed_eval_full_v1.md (thành phần dev/test) -->

## 5.5 Trả lời câu hỏi nghiên cứu

**RQ1 – XLS-R so với LFCC–LCNN.** Có. Trên test-full, cả hai cấu hình XLS-R đều có EER thấp hơn B0 v2: 3,78% (X0) và 0,95% (X1) so với 9,99%. Hiệu B0 v2 − X1 là +9,04 ± 0,96 điểm % với khoảng tin cậy ghép cặp không chứa 0 ở cả ba hạt giống. Phép so sánh ghép cặp B0 − X0 không nằm trong giao thức đăng ký trước, nên kết luận về X0 so với B0 yếu hơn: X0 có EER thấp hơn B0 ở mọi hạt giống, nhưng khoảng tin cậy riêng của X0 (1,8%–7,5%) và B0 v2 (6,3%–15,0%) vẫn chồng lấn một phần. Cần lưu ý một phần khoảng cách giữa B0 và XLS-R đến từ việc B0 dựa nhiều vào dải tần cao (mục 5.8.1), nên khoảng cách này không chỉ phản ánh chất lượng biểu diễn.

**RQ2 – Tinh chỉnh từng phần so với đóng băng.** Có. X1 giảm EER test từ 3,78% xuống 0,95%, hiệu X0 − X1 là +2,83 ± 0,17 điểm % với khoảng tin cậy không chứa 0 ở cả ba hạt giống. X1 cũng giảm mạnh tỷ lệ bỏ sót VC (8,92% → 1,55%). Chi phí tăng khoảng 63% thời gian mỗi epoch và 66% bộ nhớ GPU khi huấn luyện (mục 5.3.4), không tăng khi suy luận. Giới hạn: X0 chưa hội tụ ở trần 10 epoch, nên khoảng cách X0 − X1 có thể nhỏ hơn nếu X0 được huấn luyện lâu hơn; lưới chỉ có ba mức tầng và cấu hình tốt nhất nằm ở biên lưới.

<!-- nguồn: reports/test_results_v1.md mục 2–4; reports/error_analysis_v1.md T1a (bỏ sót VC) -->

## 5.6 Ảnh hưởng của quy mô dữ liệu huấn luyện

Gấp đôi dữ liệu huấn luyện (15.885 → 31.770 mẫu) giảm EER test của cả hai mô hình (Bảng 5.7, 5.8):

- **X1:** 0,95% → 0,49%, giảm gần một nửa; hiệu +0,46 ± 0,10 điểm %. Độ lệch chuẩn qua hạt giống cũng giảm (0,10 → 0,04 điểm %). FPR giảm từ 1,13% xuống 0,40%.
- **B0 v2:** 9,99% → 6,28%; hiệu +3,71 ± 0,51 điểm %, lớn hơn về giá trị tuyệt đối. Tuy nhiên độ lệch chuẩn tăng (0,90 → 1,39 điểm %), và trên dev-full B0 ×2 không tốt hơn B0 ×1 (8,36% so với 8,14%).

Mức giảm tương đối của hai mô hình tương đương nhau (khoảng 37% với B0 và 48% với X1), nên chưa có bằng chứng cho giả thuyết ban đầu rằng ít dữ liệu bất lợi cho B0 nhiều hơn XLS-R. Sự không nhất quán giữa dev-full và test-full của B0 ×2, cùng với dao động lớn giữa các epoch, cho thấy kết quả của B0 nhạy với epoch được chọn; một giả thuyết (chưa kiểm) là tốc độ học cố định và việc đánh giá thưa hơn tính theo số bước ở ×2 (mục 4.4.2). Thí nghiệm chỉ có hai điểm quy mô và thay đổi đồng thời số mẫu và số người nói (153 → 225), nên không vẽ được đường cong học và không tách được hai yếu tố.

<!-- nguồn: reports/test_results_v1.md mục 2, 4; docs/current_state.md mục Blocker (giả thuyết B0 ×2) -->

## 5.7 Phân tích lỗi

Phân tích lỗi được thực hiện hậu nghiệm trên điểm số đã lưu của 36 lượt chấm test và trên đặc trưng âm thanh của dev-full; không dùng để chọn mô hình hay đổi ngưỡng.

### 5.7.1 Lỗi theo loại phát ngôn

Bảng 5.9 Tỷ lệ lỗi theo loại phát ngôn trên test-full tại ngưỡng dev (TB ± SD qua 3 hạt giống)

| Mô hình | FPR bonafide | Bỏ sót VC | Bỏ sót AP | Bỏ sót replay (mô tả) |
|---|---:|---:|---:|---:|
| B0 v2 | 4,55% ± 1,27 | 33,03% ± 1,98 | 0,02% ± 0,02 | 2,78% ± 1,27 |
| X0 | 2,70% ± 0,22 | 8,92% ± 0,38 | 0,31% ± 0,11 | 38,33% ± 5,20 |
| X1 | 1,13% ± 0,26 | 1,55% ± 0,12 | 0,08% ± 0,07 | 5,28% ± 5,55 |
| X1R | 0,82% ± 0,02 | 1,85% ± 0,67 | 0,06% ± 0,08 | 11,11% ± 7,28 |
| B0 v2 ×2 | 4,37% ± 0,79 | 16,94% ± 5,11 | 0,03% ± 0,03 | 5,83% ± 4,41 |
| X1 ×2 | 0,40% ± 0,10 | 1,12% ± 0,47 | 0,04% ± 0,01 | 10,56% ± 5,55 |

<!-- nguồn: reports/error_analysis_v1.md T1a -->

VC là nguồn lỗi bỏ sót chính của mọi mô hình. B0 v2 bỏ sót một phần ba số mẫu VC trên test, trong khi AP được phát hiện gần như hoàn toàn bởi mọi mô hình. Với X1, lỗi chia khá đều giữa báo nhầm bonafide và bỏ sót VC. Nhóm replay có độ lệch chuẩn rất lớn qua hạt giống, phù hợp với việc chỉ có 120 mẫu của 3 người nói; đáng chú ý X0 bỏ sót tới 38% mẫu replay, nhưng kết quả này không đủ để kết luận.

### 5.7.2 Lỗi theo người nói

Lỗi tập trung mạnh vào một số ít người nói: với mọi mô hình, 10% người nói có nhiều lỗi nhất (18/171) chiếm từ 85% đến 99% tổng số lỗi. Với X1, chỉ 37 ± 5 người nói có ít nhất một lỗi, và trung vị tỷ lệ lỗi theo người nói bằng 0. Người nói gây nhiều lỗi nhất cho các mô hình XLS-R (`id00947`) có 194/585 phát ngôn VC bị X1 bỏ sót qua ba hạt giống; một người nói khác (`id00026`) có 184/453 phát ngôn bonafide bị X1 báo nhầm. Các người nói gây lỗi nhiều nhất cho B0 (ví dụ `id01022`, `id01023`, `id01035`) gần như không gây lỗi cho X1. Điều này giải thích vì sao khoảng tin cậy theo người nói rộng: kết quả phụ thuộc đáng kể vào việc những người nói khó có nằm trong tập đánh giá hay không.

<!-- nguồn: reports/error_analysis_v1.md T1b và bảng top 10 người nói -->

### 5.7.3 Độ ổn định giữa các hạt giống và mẫu khó

Với X1, 30.169/30.698 mẫu được phân loại đúng ở cả ba hạt giống, và chỉ 129 mẫu bị sai ở cả ba. Tập lỗi ổn định (sai ở cả ba hạt giống) của X1 gần như không trùng với B0 v2: chỉ 15/129 mẫu (11,6%) cũng bị B0 v2 sai ở cả ba hạt giống. Ngược lại, X1, X1R và X1 ×2 có tập lỗi trùng nhau đáng kể (chỉ số Jaccard khoảng 0,37–0,41). Có 46 mẫu bị sai ở mọi hạt giống của cả ba mô hình X1, X1R và X1 ×2, gồm 25 bonafide, 19 VC và 2 replay, đến từ chỉ 8 người nói. Như vậy các biến thể XLS-R chia sẻ cùng một nhóm mẫu khó, trong khi lỗi của B0 có bản chất khác hẳn.

<!-- nguồn: reports/error_analysis_v1.md T1c, T1d, T1e -->

### 5.7.4 Lỗi theo đặc trưng âm thanh

Đặc trưng âm thanh tính trên dev-full cho thấy khác biệt rõ giữa bonafide và VC (Bảng 5.10).

Bảng 5.10 Đặc trưng âm thanh theo loại phát ngôn trên dev-full (trung vị)

| Loại | Số mẫu | Độ dài (s) | Khoảng lặng hai đầu (s) | Tỷ lệ mẫu có khoảng lặng hai đầu | Mức nền nhiễu (dB) |
|---|---:|---:|---:|---:|---:|
| Bonafide | 14.151 | 4,44 | 0,000 | 13,6% (1.930) | −26,93 |
| VC | 12.253 | 4,12 | 1,465 | 92,4% (11.320) | −54,44 |
| AP | 12.253 | 4,12 | 0,000 | 1,1% (133) | −25,04 |
| Replay (mô tả) | 120 | 2,94 | 0,122 | 100% (120) | −39,99 |

<!-- nguồn: reports/error_analysis_v1.md D1 (khoảng lặng: khung 400/bước 160, ngưỡng max − 40 dB) -->

Hầu hết mẫu VC có khoảng lặng ở hai đầu (trung vị 1,47 giây) và nền nhiễu rất thấp (khoảng −54 dB), trong khi bonafide và AP hầu như không có khoảng lặng hai đầu và có nền nhiễu khoảng −25 đến −27 dB. Đây là đặc điểm của quy trình tạo dữ liệu, không phải bản chất của tiếng nói giả mạo. Tỷ lệ lỗi của X1 phân theo tứ phân vị của các đặc trưng này cho thấy:

- Mẫu bonafide **có** khoảng lặng hai đầu bị X1 báo nhầm 2,04%, gấp khoảng 3,6 lần mẫu bonafide không có khoảng lặng (0,57%); mẫu bonafide có nền nhiễu thấp nhất (tứ phân vị dưới) bị báo nhầm 2,04%, so với 0,21% ở tứ phân vị trên.
- Mẫu VC có ít khoảng lặng nhất (tứ phân vị dưới) bị X1 bỏ sót 5,40%, trong khi ba tứ phân vị còn lại chỉ 0,02%; tương tự, mẫu VC có nền nhiễu cao nhất bị bỏ sót 5,46%, so với khoảng 0,01% ở các nhóm khác.

Nói cách khác, lỗi của X1 tập trung đúng vào những mẫu "ngược" với quy luật của dữ liệu: bonafide trông giống VC về khoảng lặng và nền nhiễu bị báo nhầm, VC trông giống bonafide bị bỏ sót. X1 ×2 có cùng xu hướng nhưng ở mức thấp hơn (bỏ sót 1,15% và 1,13% ở các nhóm tương ứng). Đây là tương quan, không chứng minh quan hệ nhân quả, nhưng là dấu hiệu mạnh rằng mô hình có dùng khoảng lặng và nền nhiễu như một phần căn cứ quyết định. Mục 5.8.2 kiểm tra trực tiếp điều này bằng phép can thiệp.

<!-- nguồn: reports/error_analysis_v1.md D2 (bonafide: edge_silence Q1 0,57% / Q4 2,04%; noise_floor Q1 2,04% / Q4 0,21%; VC: edge_silence Q1 5,40% / Q2–Q4 0,02%; noise_floor Q4 5,46%) -->

## 5.8 Phân tích đường tắt

### 5.8.1 Đường tắt từ tần số lấy mẫu

**Bối cảnh.** Bảng chéo trên toàn bộ tập huấn luyện 15.885 mẫu và dev-full 38.777 mẫu xác nhận 100% mẫu VC có tần số lấy mẫu gốc 40 kHz và 100% mẫu thuộc các nhóm còn lại ở 16 kHz. Nếu phép hạ tần số để lại dấu vết gần 8 kHz, dấu vết này trùng hoàn toàn với nhãn VC.

<!-- nguồn: reports/shortcut_feature_audit.md "Bảng chéo sample rate gốc × lớp" -->

**Phổ dải cao.** Phổ được đo trên một tập con phân tầng của dev-full gồm 3.120 mẫu (1.000 bonafide, 1.000 VC, 1.000 AP, 120 replay), kèm 1.000 mẫu bonafide cho qua chu trình lấy mẫu lại 16 → 40 → 16 kHz để mô phỏng dấu vết hạ tần số (Bảng 5.11, Hình 5.3).

Bảng 5.11 Công suất tương đối dải cao theo nhóm trên dev-full, trung vị [P25; P75] (dB)

| Nhóm | 6–7 kHz | 7,5–7,8 kHz | 7,95–8 kHz |
|---|---:|---:|---:|
| Bonafide | −36,16 [−40,33; −30,97] | −47,63 [−52,60; −41,77] | −59,02 [−64,08; −53,37] |
| VC | −38,10 [−47,04; −33,63] | −54,88 [−80,18; −49,14] | −69,99 [−91,58; −63,44] |
| AP | −25,64 [−27,20; −23,96] | −33,39 [−35,29; −31,68] | −43,32 [−45,12; −41,53] |
| Replay (mô tả) | −27,31 [−34,71; −19,50] | −33,72 [−50,53; −26,48] | −41,23 [−63,20; −34,42] |
| Bonafide sau chu trình 16→40→16 kHz | −37,47 [−41,58; −32,25] | −53,94 [−58,89; −48,06] | −66,12 [−71,18; −60,47] |

<!-- nguồn: reports/highband_spectrum_dev.md -->

![Hình 5.3 Phổ dải cao trung bình theo nhóm trên dev-full](../../docs/figures/hinh_4_3_pho_dai_cao_theo_nhom.png)

VC có năng lượng sát 8 kHz thấp hơn bonafide khoảng 11 dB, và bonafide sau chu trình lấy mẫu lại dịch về gần VC, xác nhận dấu vết bộ lọc chống chồng phổ. AP và replay có năng lượng dải cao lớn hơn bonafide. Bản thân phân bố phổ chưa chứng minh mô hình dùng đường tắt.

**Phép can thiệp lúc chấm.** Mô hình đã huấn luyện được chấm lại trên bốn điều kiện: âm thanh gốc; bonafide qua chu trình 16 → 40 → 16 kHz; lọc thông thấp 7 kHz; lọc thông thấp 4 kHz (chỉ đo độ bền). Ngưỡng giữ nguyên từ dev-full. Ngưỡng chỉ báo được đăng ký trước: chỉ báo mạnh nếu chu trình lấy mẫu lại làm FPR bonafide tăng từ 10 điểm % trở lên, hoặc lọc 7 kHz làm EER của VC tăng từ 3 lần trở lên trong khi EER của AP tăng dưới 1,5 lần. Trên dev-full, B0 v2 có chỉ báo mạnh ở hai trên ba hạt giống (FPR bonafide tăng 7,67, 11,71 và 10,45 điểm % sau chu trình lấy mẫu lại), còn X1 chỉ có chỉ báo yếu (FPR tăng 0,10 điểm % với X1 cuối). Bảng 5.12 trình bày kết quả tương ứng trên test-full.

<!-- nguồn: v5 mục 4.8 (ngưỡng chỉ báo, số dev); reports/shortcut_probe_dev.md, shortcut_probe_dev_x1_final.md; docs/decisions.md D031 -->

![Hình 5.4 EER tổng theo bốn điều kiện can thiệp băng tần trên dev-full](../../docs/figures/hinh_4_4_band_limit_ablation.png)

Bảng 5.12 EER trên test-full theo điều kiện can thiệp băng tần (TB ± SD qua 3 hạt giống, chỉ mô tả)

| Mô hình | Gốc | Chu trình 16→40→16 kHz | Lọc 7 kHz | Lọc 4 kHz | ΔFPR bonafide khi qua chu trình (điểm %) |
|---|---:|---:|---:|---:|---:|
| B0 v2 | 9,99% ± 0,90 | 14,64% ± 0,19 | 17,93% ± 3,71 | 49,38% ± 5,38 | +8,07 ± 1,23 |
| X1 | 0,95% ± 0,10 | 1,06% ± 0,07 | 1,03% ± 0,12 | 1,28% ± 0,13 | +0,25 ± 0,02 |

<!-- nguồn: reports/test_results_v1.md mục 2 (B0-v2/X1 theo điều kiện), mục 5 (ΔFPR bonafide) -->

Trên test-full, kết quả nhất quán với dev-full. B0 v2 nhạy mạnh với mọi can thiệp dải cao: chu trình lấy mẫu lại làm khoảng 8 điểm % mẫu bonafide bị báo nhầm thêm, lọc 7 kHz gần như gấp đôi EER và lọc 4 kHz đưa B0 về mức gần đoán ngẫu nhiên (EER 49,38%, ROC-AUC 0,53). Mức tăng EER của AP khi lọc 7 kHz (trung bình gấp 23 lần) lớn hơn nhiều so với VC (gấp 1,33 lần), cho thấy B0 dùng rộng rãi thông tin dải cao chứ không chỉ dấu vết riêng của VC. Ngược lại, X1 gần như không đổi: chu trình lấy mẫu lại chỉ làm FPR tăng 0,25 điểm %, lọc 7 kHz chỉ tăng EER 0,08 điểm %, và ngay cả lọc 4 kHz, EER vẫn chỉ 1,28%.

<!-- nguồn: reports/test_results_v1.md mục 5 (tỷ số EER VC 1,3330; AP 23,2244 cho B0; ROC-AUC lowpass_4k B0 0,529886) -->

**Huấn luyện không có dải trên 7 kHz (X1R).** Phép can thiệp lúc chấm chỉ cho biết mô hình nhạy với dải cao đến đâu. X1R trả lời câu hỏi bổ sung: nếu mô hình không bao giờ được thấy dải trên 7 kHz thì hiệu năng còn lại bao nhiêu. Phép kiểm tính hợp lệ trên dev xác nhận X1R thực sự không còn nhạy với dấu vết lấy mẫu lại: chu trình 16 → 40 → 16 kHz làm FPR bonafide thay đổi 0, −0,1 và 0 điểm % ở ba hạt giống, trong ngưỡng kỳ vọng ≤ 0,5 điểm %. Trên test-full, X1R đạt EER 0,89% ± 0,13, không khác biệt có ý nghĩa với X1 trên âm thanh gốc (hiệu −0,06 ± 0,20 điểm %, khoảng tin cậy chứa 0 ở cả ba hạt giống). Như vậy hiệu năng cao của X1 không phụ thuộc vào thông tin trên 7 kHz, kể cả dấu vết hạ tần số.

<!-- nguồn: reports/x1r_roundtrip_dev.md; reports/test_results_v1.md mục 4 (D035) -->

**Kết luận về tần số lấy mẫu.** Ở mức các phép thử phát hiện được, EER thấp của X1 không được giải thích bởi dấu vết hạ tần số 40 → 16 kHz. B0 v2 phụ thuộc đáng kể vào dải tần cao, nên EER của B0 và khoảng cách giữa B0 với XLS-R phải được diễn giải kèm giới hạn này. Lọc thông thấp bỏ cả thông tin hợp lệ ở dải cao, nên mức tăng EER của B0 không hoàn toàn do đường tắt.

### 5.8.2 Đường tắt từ khoảng lặng và nền nhiễu

**Chỉ báo trên dữ liệu thô (SC-01).** Trước khi đo hành vi mô hình, đồ án kiểm tra xem riêng các đặc trưng đơn giản (độ dài, tỷ lệ đệm, khoảng lặng, mức nền nhiễu và các đặc trưng tương tự) có phân biệt được hai lớp hay không. Một bộ phân loại hồi quy logistic chỉ dùng các đặc trưng này, huấn luyện trên tập huấn luyện, đạt EER 8,76% trên dev-full khi phân biệt bonafide với VC (khoảng tin cậy 95% theo người nói [4,18%; 17,52%]). Theo ngưỡng đăng ký trước (mạnh nếu EER ≤ 10%), đây là chỉ báo mạnh rằng dữ liệu chứa đường tắt khai thác được. Đáng chú ý, mức này còn tốt hơn mô hình cơ sở B0 v2 trên VC (11,38%).

<!-- nguồn: reports/shortcut_feature_audit.md (mức chỉ báo mạnh, logistic bonafide_vs_vc full EER dev 8,7626%, CI [4,1763; 17,5234]) -->

**Phép can thiệp lúc chấm (SC-02).** Trên 2.000 mẫu dev (1.000 bonafide, 1.000 VC), mỗi mô hình được chấm lại với hai biến đổi áp lên dạng sóng gốc trước khi cắt đoạn: cắt khoảng lặng hai đầu (khung 400 mẫu, ngưỡng lặng thấp hơn cực đại 40 dB) và cộng nhiễu trắng Gauss ở mức thấp hơn năng lượng khung lớn nhất 45 dB. Chỉ báo được xác định trước: mạnh nếu tỷ lệ bỏ sót VC tăng ≥ 10 điểm % hoặc EER tăng ≥ 3 lần và ≥ 1 điểm %; trung bình nếu bỏ sót VC tăng ≥ 3 điểm % hoặc EER tăng ≥ 1,5 lần và ≥ 0,5 điểm %; "độ bền kém" nếu FPR bonafide tăng ≥ 3 điểm % trong khi bỏ sót VC tăng dưới 3 điểm %.

Bảng 5.13 Kết quả phép can thiệp khoảng lặng và nền nhiễu trên 2.000 mẫu dev (hạt giống 2026)

| Mô hình | Điều kiện | EER | Bỏ sót VC | FPR | Chỉ báo | Mức tổng |
|---|---|---:|---:|---:|---|---|
| B0 v2 | Gốc | 12,0% | 17,8% | 7,7% | — | **Mạnh** |
| | Cắt khoảng lặng | 21,0% | 42,5% | 7,6% | Mạnh | |
| | Cộng nhiễu nền | 19,9% | 25,8% | 13,7% | Trung bình | |
| X1 | Gốc | 1,2% | 1,1% | 1,2% | — | **Trung bình** |
| | Cắt khoảng lặng | 1,4% | 2,3% | 1,2% | Yếu | |
| | Cộng nhiễu nền | 2,5% | 1,5% | 5,6% | Trung bình, độ bền kém | |
| X1R | Gốc | 1,4% | 1,5% | 0,8% | — | **Trung bình** |
| | Cắt khoảng lặng | 1,6% | 1,8% | 0,7% | Yếu | |
| | Cộng nhiễu nền | 2,1% | 0,8% | 3,6% | Trung bình | |
| X1 ×2 | Gốc | 0,3% | 0,0% | 0,3% | — | **Mạnh** |
| | Cắt khoảng lặng | 1,2% | 4,0% | 0,1% | Trung bình | |
| | Cộng nhiễu nền | 3,0% | 9,0% | 0,8% | Mạnh | |

<!-- nguồn: reports/shortcut_probe_sc02.md, reports/shortcut_probe_sc02_scale2.md; định nghĩa chỉ báo: shortcut_probe_sc02.json definitions.indicator_rules -->

Kết quả cho thấy:

- **B0 v2 phụ thuộc mạnh vào khoảng lặng:** cắt khoảng lặng hai đầu làm tỷ lệ bỏ sót VC tăng từ 17,8% lên 42,5%.
- **X1 phụ thuộc ở mức trung bình:** cắt khoảng lặng chỉ ảnh hưởng nhẹ, nhưng cộng nhiễu nền làm FPR bonafide tăng từ 1,2% lên 5,6%, tức mô hình kém bền với nhiễu cộng. X1R cho kết quả tương tự, nên việc bỏ dải trên 7 kHz không giải quyết đường tắt này.
- **X1 ×2 phụ thuộc mạnh hơn X1 ×1:** EER gốc thấp hơn (0,3%), nhưng cộng nhiễu nền làm 9,0% mẫu VC bị bỏ sót và cắt khoảng lặng làm 4,0% bị bỏ sót. Nhiều dữ liệu hơn từ cùng một quy trình tạo dữ liệu giúp mô hình khai thác đường tắt hiệu quả hơn, chứ không tự loại bỏ nó.

Giới hạn: phép thử chỉ chạy một hạt giống cho mỗi mô hình và trên 2.000 mẫu dev; cắt khoảng lặng và cộng nhiễu cũng làm thay đổi nội dung hợp lệ và vị trí đoạn 4 giây được cắt, nên EER tăng không hoàn toàn do đường tắt; cộng nhiễu đồng thời là phép thử độ bền. Dù vậy, kết quả này nhất quán với phân tích lỗi theo đặc trưng âm thanh ở mục 5.7.4.

### 5.8.3 Thử giảm phụ thuộc bằng tăng cường dữ liệu (X1A)

X1A được huấn luyện với hai phép tăng cường cắt khoảng lặng và cộng nhiễu trắng ngẫu nhiên (mục 4.4.3) và được đánh giá theo ba tiêu chí đăng ký trước, so với X1 ×1 hạt giống 2026 (Bảng 5.14).

Bảng 5.14 Kết quả X1A theo tiêu chí đăng ký trước (chỉ dev, 1 hạt giống)

| Tiêu chí | X1A | Mốc | Kết quả |
|---|---|---|---|
| (i) EER dev-full (38.777 mẫu) | 1,47% | ≤ 1,12% (EER X1 + 0,30 điểm %) | Không đạt |
| (ii) Mức tổng SC-02 | Yếu | Thấp hơn "trung bình" | Đạt |
| (iii) Nhiễu nền −30 dB (điều kiện giữ riêng) | Trung bình | Không cao hơn "trung bình" | Đạt |

<!-- nguồn: reports/shortcut_probe_sc02_x1a.md "Tiêu chí đăng ký trước D038" -->

Tăng cường dữ liệu giảm được mức phụ thuộc đo bằng SC-02 từ trung bình xuống yếu. Ở điều kiện nhiễu nền mạnh hơn mọi mức có trong huấn luyện (−30 dB), FPR bonafide của X1A tăng lên 28,0%, thấp hơn đáng kể so với 47,1% của X1, nhưng vẫn rất cao. Đổi lại, EER dev-full tăng từ 0,82% lên 1,47%, vượt mức chấp nhận đăng ký trước. Theo tiêu chí tổng hợp, X1A **không đạt**. Kết quả cho thấy có sự đánh đổi giữa EER trên dữ liệu cùng phân bố và độ bền với khoảng lặng, nhiễu nền: một phần EER thấp của X1 đến từ đặc điểm của quy trình tạo dữ liệu, và khi buộc mô hình không dựa vào đặc điểm đó thì EER tăng. Giới hạn: X1A chỉ có một hạt giống; tăng cường dùng cùng họ biến đổi với SC-02 nên tiêu chí (ii) chủ yếu đo độ bất biến với chính các biến đổi đó; điều kiện −30 dB chỉ giữ riêng một phần vì vẫn là nhiễu trắng.

<!-- nguồn: reports/shortcut_probe_sc02_x1a.md (FPR noise_floor_30: X1A 28,0%, X1 47,1%); EER X1 seed 2026 dev 0,816211% -->

### 5.8.4 Tổng hợp về đường tắt

Kết quả của các phép kiểm tra đường tắt ở mục 5.8.1–5.8.3 cho mô hình cơ sở và mô hình chính được tổng hợp trong Bảng 5.15.

Bảng 5.15 Tổng hợp mức phụ thuộc vào các đường tắt nghi ngờ

| Đường tắt nghi ngờ | B0 v2 | X1 | Bằng chứng chính |
|---|---|---|---|
| Dấu vết hạ tần số 40 → 16 kHz / dải cao | Phụ thuộc mạnh | Không phát hiện | Can thiệp băng tần dev và test, X1R |
| Khoảng lặng hai đầu | Phụ thuộc mạnh | Yếu (×1), trung bình (×2) | SC-02, phân tích lỗi theo đặc trưng |
| Nền nhiễu | Trung bình | Trung bình, kém bền với nhiễu (×1); mạnh (×2) | SC-02, phân tích lỗi theo đặc trưng, X1A |

Kết luận: X1 không dựa vào đường tắt tần số lấy mẫu, nhưng có dựa một phần vào khoảng lặng và nền nhiễu, những đặc điểm gắn với quy trình tạo dữ liệu VC của bản phát hành. Vì vậy EER dưới 1% của X1 phản ánh hiệu năng trên dữ liệu có cùng quy trình tạo, và không nên hiểu là hiệu năng trên tiếng nói giả mạo trong điều kiện thực tế.

## 5.9 Kiểm tra tính hợp lệ khi EER thấp

Do X1 có EER dưới 1%, các kiểm tra sau đã được thực hiện trước khi chấp nhận kết quả:

- **Rò rỉ người nói và tệp:** không có người nói hay tệp chung giữa tập huấn luyện, dev-full và test-full (mục 3.2, 3.6).
- **Rò rỉ nội dung:** mọi tập được khử trùng theo mã băm nội dung, không có nhóm trùng chéo giữa các tập (mục 3.4, 3.6).
- **Tần số lấy mẫu:** mọi dạng sóng được chuẩn hóa về 16 kHz; dấu vết hạ tần số không giải thích được EER của X1 (mục 5.8.1).
- **Biên độ:** chuẩn hóa theo đỉnh áp dụng chung cho mọi nhóm; XLS-R còn chuẩn hóa từng đoạn về phương sai 1, nên gần như bất biến với biên độ.
- **Độ dài:** mọi phát ngôn được cắt về cùng 4 giây; một đặc trưng độ dài đơn lẻ chỉ đạt EER khoảng 46% trên dev, gần đoán ngẫu nhiên.
- **Tái tạo điểm số:** chương trình chấm test tái tạo điểm số dev-full trên một máy khác (Colab T4) với EER không đổi và không mẫu nào đổi quyết định.
- **Tính lại chỉ số:** EER, ROC-AUC và khoảng tin cậy của toàn bộ 36 lượt chấm test được tính lại độc lập từ điểm số lưu và khớp kết quả gốc.

<!-- nguồn: reports/leakage_check.md, closed_eval_full_v1.md; reports/shortcut_feature_audit.md (duration_s EER dev 46,08%); docs/current_state.md PREGATE-02 T4, TEST-REPORT-01 -->

Các kiểm tra không loại trừ được: đường tắt từ khoảng lặng và nền nhiễu (đã xác nhận một phần ở mục 5.8.2), đường tắt từ codec hay nguồn thu âm (thông tin mô tả không có trường này nên không kiểm được), và hiện tượng lạc quan do chọn cấu hình trên dev-full (đã thấy ở mức tăng nhỏ trên test).

## 5.10 Phép thử ngoài phân bố

Các mục trước đều đánh giá trên dữ liệu cùng quy trình tạo với tập huấn luyện. Để quan sát hành vi của mô hình trên tiếng nói thu ngoài quy trình đó, đồ án thực hiện một phép thử định tính hậu nghiệm (D039). Phép thử không tính EER, không thay thế kết quả ở mục 5.4 và không được dùng để chọn mô hình hay chỉnh ngưỡng.

### 5.10.1 Dữ liệu và cách chấm

Dữ liệu gồm 90 tệp do tác giả tự thu và tự tạo, mỗi tệp chứa một trong 10 câu tiếng Việt cố định (hoàn tất ngày 12/12/2026):

- **Nhóm A, tiếng nói thật (30 tệp):** một người nói đọc 10 câu trong ba điều kiện: điện thoại trong phòng yên tĩnh (A1), micro máy tính xách tay (A2) và điện thoại có tiếng ồn nền tự nhiên (A3).
- **Nhóm B, tiếng nói tổng hợp TTS (40 tệp):** ba công cụ với bốn giọng, mỗi giọng 10 câu: giọng Microsoft An có sẵn trong Windows (nam), hai giọng Edge TTS HoaiMy (nữ) và NamMinh (nam), và mô hình VITS mã nguồn mở MMS-TTS tiếng Việt chạy cục bộ.
- **Nhóm C, phát lại (10 tệp):** các tệp A1 được phát qua loa máy tính xách tay và thu lại bằng điện thoại.
- **Nhóm D, nén (10 tệp):** các tệp A1 được nén sang MP3 128 kbps.

Mọi tệp được giữ nguyên, không cắt khoảng lặng, không lọc nhiễu và không loại tệp nào sau khi xem điểm. Ba mô hình được chấm bằng đúng quy trình của chương trình minh họa (Chương 6: cửa sổ 4 giây, bước 2 giây, trung bình xác suất), với ngưỡng cố định tại EER dev-full của từng mô hình: X1 ×2 (hạt giống 2027, mô hình của chương trình minh họa), X1 ×1 (hạt giống 2026) và X1A (hạt giống 2026).

<!-- nguồn: reports/ood_probe_v1.md mục 1 (metadata SHA-256 d1398f1c…, 90/90 tệp được chấm, 0 tệp bị loại; threshold và SHA checkpoint của ba mô hình); data/raw/ood_probe_v1/metadata.csv -->

### 5.10.2 Kết quả

Bảng 5.16 Số tệp chấm đúng theo nhóm trong phép thử ngoài phân bố (ngưỡng dev-full của từng mô hình)

| Nhóm | Nhãn kỳ vọng | n | X1 ×2 | X1 ×1 | X1A |
|---|---|---:|---:|---:|---:|
| A Tiếng nói thật | bonafide | 30 | 26 | 30 | 29 |
| B TTS | spoof | 40 | 35 | 29 | 34 |
| C Phát lại | spoof | 10 | 1 | 0 | 0 |
| D Nén MP3 | bonafide | 10 | 9 | 10 | 9 |
| **Tổng** | | **90** | **71** | **69** | **72** |

<!-- nguồn: reports/ood_probe_v1.md mục 3 (bảng theo nhóm của từng mô hình); Claude tính lại từ per_file trong reports/ood_probe_v1.json: 71/69/72 khớp -->

Bảng 5.17 Số tệp TTS bị phát hiện theo từng giọng (trên 10 tệp mỗi giọng)

| Giọng | Công cụ | Khoảng lặng hai đầu | X1 ×2 | X1 ×1 | X1A |
|---|---|---|---:|---:|---:|
| Microsoft An (nam) | Windows SAPI | Giá trị 0 tuyệt đối | 10 | 10 | 10 |
| HoaiMy (nữ) | Edge TTS | Giá trị 0 tuyệt đối | 10 | 10 | 10 |
| NamMinh (nam) | Edge TTS | Giá trị 0 tuyệt đối | 7 | 7 | 8 |
| MMS-TTS | VITS cục bộ | Nền khác 0 (khoảng −46 đến −70 dB) | 8 | 2 | 6 |

<!-- nguồn: reports/ood_probe_v1.json per_file (đếm theo tên tệp B_<giọng>_sNN, so file_score với threshold); noise_floor_db trong reports/ood_probe_v1.md danh sách tệp sai -->

Các quan sát chính:

- **Phát lại ngoài miền gần như không bị phát hiện.** Cả ba mô hình bỏ sót 9–10 trên 10 tệp phát lại, phần lớn với điểm gần 0. Tệp phát lại duy nhất bị X1 ×2 gắn nhãn giả mạo (câu 9) có bản gốc A1 cũng bị chính mô hình này báo nhầm với điểm gần 1. Như vậy quyết định trên nhóm C bám theo bản gốc chứ không phản ánh dấu vết phát lại, và có thể coi cả ba mô hình đều không phát hiện được phát lại trong điều kiện này.
- **TTS được phát hiện phần lớn nhưng không đều giữa các giọng.** Hai giọng có khoảng lặng hai đầu là giá trị 0 tuyệt đối (Microsoft An, HoaiMy) bị phát hiện 10/10 ở cả ba mô hình. Giọng khó nhất là MMS-TTS, giọng duy nhất có nền khác 0, đặc biệt với X1 ×1 (2/10). Tuy nhiên giọng NamMinh cũng có khoảng lặng giá trị 0 mà vẫn bị bỏ sót 2–3 tệp, nên khoảng lặng không giải thích được toàn bộ hành vi.
- **Ba mô hình đánh đổi khác nhau giữa báo nhầm và bỏ sót.** X1 ×1 không báo nhầm tệp tiếng nói thật nào (0/40 tệp nhóm A và D) nhưng bỏ sót TTS nhiều nhất; X1 ×2 phát hiện TTS tốt hơn nhưng báo nhầm 5/40 tệp tiếng nói thật, gồm hai tệp thu bằng micro máy tính có nền rất sạch và khoảng lặng dài; X1A ở giữa (báo nhầm 2/40).
- **Nén MP3 128 kbps không làm đổi quyết định nào.** Với cả ba mô hình, quyết định trên 10 tệp nhóm D trùng hoàn toàn với quyết định trên 10 tệp A1 tương ứng.

<!-- nguồn: reports/ood_probe_v1.md danh sách tệp chấm sai (C_replay_S1_s09 0,9973 và A1_S1_s09 0,999981 với X1 ×2; A2_02, A2_10 nền −60,3 và −56,7 dB, khoảng lặng 1,54 và 0,51 s); so khớp A1/D từ reports/ood_probe_v1.json -->

### 5.10.3 Phân tích nhóm phát lại

Kết quả trên nhóm C trái ngược với test-full, nơi X1 ×1 chỉ bỏ sót 1,67–11,67% và X1 ×2 bỏ sót 5,83–16,67% trong 120 mẫu phát lại tùy hạt giống (mục 5.7.1). Có hai yếu tố giải thích hợp lý. Thứ nhất, phát lại chiếm rất ít trong dữ liệu huấn luyện: 55/15.885 mẫu (0,35%) ở tập ×1 và 109/31.770 mẫu (0,34%) ở tập ×2, toàn bộ tập huấn luyện đóng chỉ có 520 mẫu phát lại từ 13 người nói. Mô hình vì vậy có thể chỉ học đặc điểm kênh thu của quy trình phát lại trong VSASV. Thứ hai, đặc điểm phổ của phát lại tự thu khác hẳn phát lại trong VSASV (Bảng 5.18): phát lại VSASV có nhiều năng lượng tần thấp hơn tiếng nói thật cùng người nói, còn phát lại qua loa máy tính xách tay mất tần thấp và có năng lượng trên 4 kHz cao hơn nhiều.

Bảng 5.18 Đặc trưng phổ của tiếng nói phát lại và tiếng nói thật (trung vị, 16 kHz)

| Nguồn | n | Năng lượng dưới 300 Hz | Năng lượng trên 4 kHz | Tần số chứa 95% năng lượng |
|---|---:|---:|---:|---:|
| Phát lại VSASV (dev-full) | 120 | −3,4 dB | −19,0 dB | 3,3 kHz |
| Tiếng nói thật VSASV, cùng người nói (dev-full) | 120 | −8,5 dB | −22,7 dB | 2,6 kHz |
| Phát lại tự thu (nhóm C) | 10 | −6,6 dB | −9,6 dB | 5,0 kHz |
| Tiếng nói thật tự thu (A1) | 10 | −2,1 dB | −21,3 dB | 1,4 kHz |

<!-- nguồn: .cache/ood01/c_vs_dev.log (script .cache/ood01/c_vs_dev.py; năng lượng dải tính theo tỷ lệ trên tổng phổ); số replay: data/splits/closed_train.csv (520 mẫu, 13 người nói), reports/development_manifest_20k_v2.md, reports/development_manifest_scale2_v1.md (55 và 109); bỏ sót replay test-full của X1 seed 2026–2028: reports/error_analysis_v1.md -->

Đây là phân tích mô tả trên 10 tệp từ một cặp loa–micro, chưa có thí nghiệm can thiệp, nên chỉ nêu giả thuyết chứ không khẳng định nguyên nhân.

### 5.10.4 Giới hạn

- Chỉ có một người nói cho nhóm A, C và D, và mỗi giọng TTS chỉ có 10 câu; các tệp của cùng một người nói không độc lập, nên khoảng tin cậy Wilson trong báo cáo gốc lạc quan hơn thực tế và không được dùng để so sánh mô hình.
- Công cụ TTS được chọn theo khả năng tiếp cận; đây không phải đánh giá trên các bộ sinh tiếng nói chưa thấy theo một giao thức chuẩn. Phát lại chỉ dùng một cặp loa–micro; một tệp phát lại (câu 6) bị cắt khoảng 0,16 giây cuối câu và được giữ nguyên theo quy tắc không loại tệp.
- Kết quả chỉ minh họa hành vi của mô hình ngoài phân bố, không thay thế EER trên test-full và không được dùng để chọn mô hình.

Tóm lại, trên dữ liệu ngoài quy trình của VSASV, các mô hình phát hiện được phần lớn TTS nhưng không đều giữa các giọng, có xu hướng dựa vào khoảng lặng giá trị 0, và hầu như không phát hiện được phát lại qua thiết bị khác. Điều này củng cố kết luận ở mục 5.8 rằng EER rất thấp trên test-full chưa phản ánh hiệu năng trong điều kiện thực tế.

## 5.11 Thảo luận

**Về hiệu năng.** Trên giao thức của đồ án, biểu diễn tự giám sát XLS-R vượt rõ đặc trưng thủ công LFCC, và tinh chỉnh từng phần vượt rõ đóng băng; cả hai kết quả bền qua ba hạt giống và qua so sánh ghép cặp theo người nói. Điều này nhất quán với các nghiên cứu trên tiếng Anh [@tak2022], [@wang2022ssl], và cho thấy XLS-R tiền huấn luyện đa ngôn ngữ chuyển tốt sang tiếng Việt.

**Về ý nghĩa của EER thấp.** Phân tích đường tắt cho thấy cần thận trọng với con số EER dưới 1%. Dữ liệu VC của bản phát hành mang các dấu hiệu quy trình rất rõ: tần số lấy mẫu gốc khác, khoảng lặng hai đầu dài và nền nhiễu thấp; riêng các đặc trưng đơn giản đã phân biệt được bonafide với VC ở EER khoảng 9%. X1 không dựa vào dấu vết tần số lấy mẫu nhưng có dựa một phần vào khoảng lặng và nền nhiễu, và mức phụ thuộc tăng khi có nhiều dữ liệu hơn. Khi buộc mô hình bớt phụ thuộc bằng tăng cường dữ liệu (X1A), EER trên dữ liệu cùng phân bố tăng lên. Do đó EER trên test-full nên được hiểu là cận dưới lạc quan của lỗi trong điều kiện thực tế.

**Về dữ liệu ngoài phân bố.** Phép thử định tính ở mục 5.10 cho thấy cùng một xu hướng từ phía dữ liệu thực tế: các giọng TTS có khoảng lặng giá trị 0 bị phát hiện dễ nhất, giọng có nền khác 0 khó hơn, và phát lại qua thiết bị khác hầu như không bị phát hiện. Ba mô hình X1 ×1, X1 ×2 và X1A đánh đổi khác nhau giữa báo nhầm tiếng nói thật và bỏ sót tiếng nói giả, nên mô hình có EER thấp nhất trên test-full không nhất thiết là mô hình phù hợp nhất cho mọi điều kiện sử dụng.

**Về mô hình cơ sở.** B0 v2 vừa có EER cao hơn, vừa phụ thuộc nhiều đường tắt hơn (dải cao, khoảng lặng), vừa có ngưỡng kém ổn định khi chuyển sang dữ liệu mới. Khoảng cách giữa B0 và XLS-R vì vậy lớn hơn về độ tin cậy so với những gì EER đơn thuần thể hiện.

**Giới hạn chung.** (a) Kết quả chỉ áp dụng cho bản phát hành công khai của VSASV, với nhóm replay quá nhỏ và chỉ hai loại tấn công chính; (b) tập huấn luyện chỉ bằng khoảng 10,5% (hoặc 21% ở ×2) tập huấn luyện gốc; (c) lưới siêu tham số nhỏ, tốc độ học cố định, X0 chưa hội tụ, cấu hình X1 tốt nhất nằm ở biên lưới; (d) các so sánh ghép cặp không hiệu chỉnh cho so sánh nhiều lần; (e) các phân tích lỗi và X1A là hậu nghiệm; (f) tấn công chưa thấy và điều kiện kênh truyền khác chỉ được quan sát định tính trên 90 tệp tự thu của một người nói (mục 5.10), chưa được đánh giá định lượng.

## 5.12 Kết luận chương

Trên test-full, EER trung bình là 9,99% với B0 v2, 3,78% với X0 và 0,95% với X1; X1 thấp hơn cả B0 và X0 với khoảng tin cậy ghép cặp không chứa 0 ở cả ba hạt giống, trả lời khẳng định cho RQ1 và RQ2. Gấp đôi dữ liệu huấn luyện giảm EER của X1 xuống 0,49% và của B0 xuống 6,28%. X1 không dựa vào dấu vết tần số lấy mẫu (X1R đạt EER tương đương 0,89%), trong khi B0 phụ thuộc mạnh vào dải tần cao. Tuy nhiên cả hai loại mô hình đều dựa một phần vào khoảng lặng và nền nhiễu của dữ liệu VC; tăng cường dữ liệu giảm được mức phụ thuộc này nhưng làm EER tăng. Trên 90 tệp tự thu ngoài phân bố, các mô hình phát hiện phần lớn tiếng nói TTS nhưng hầu như không phát hiện được phát lại qua thiết bị khác. Chương tiếp theo trình bày chương trình minh họa sử dụng mô hình X1 đã chọn.
