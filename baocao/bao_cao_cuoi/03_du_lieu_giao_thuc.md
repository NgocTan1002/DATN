# CHƯƠNG 3 DỮ LIỆU VÀ GIAO THỨC THỰC NGHIỆM

Chương này mô tả dữ liệu mà đồ án sử dụng và giao thức thực nghiệm được khóa trước khi huấn luyện: kiểm kê bản phát hành VSASV, chia tập theo người nói, khử trùng nội dung, các tập huấn luyện và đánh giá, quy trình tiền xử lý âm thanh, dữ liệu dạng sóng đóng gói và nguyên tắc sử dụng tập kiểm thử. Mọi số liệu trong chương được lấy từ các báo cáo do mã nguồn sinh ra trong thư mục `reports/` của dự án.

## 3.1 Bản phát hành dữ liệu VSASV

### 3.1.1 Kiểm kê thông tin mô tả

Đồ án sử dụng bản phát hành công khai của VSASV trên Hugging Face [@vsasv_hf], được ghi nhận với định danh *VSASV-HF-public-snapshot-v1*. Tệp thông tin mô tả của bản phát hành liệt kê từng bản ghi cùng mã người nói, nhãn và loại phát ngôn. Phép kiểm tra cấu trúc không phát hiện giá trị thiếu, dòng trùng, tệp trùng, mã người nói sai tiền tố hay tên tệp sai quy tắc. Bảng 3.1 so sánh số bản ghi của bản phát hành với số liệu công bố trong bài báo VSASV [@vsasv].

Bảng 3.1 So sánh bản phát hành công khai với số liệu trong bài báo VSASV

| Loại phát ngôn | Bản phát hành | Bài báo | Chênh lệch | Tỷ lệ phát hành/bài báo |
|---|---:|---:|---:|---:|
| Bonafide | 98.305 | 164.374 | −66.069 | 59,81% |
| Chuyển đổi giọng nói (VC) | 60.949 | 100.564 | −39.615 | 60,61% |
| Nhiễu đối kháng (AP) | 60.949 | 16.731 | +44.218 | 364,29% |
| Phát lại (replay) | 760 | 57.571 | −56.811 | 1,32% |
| **Tổng** | **220.963** | **339.240** | **−118.277** | **65,13%** |

<!-- nguồn: reports/vsasv_snapshot_verification.md mục "Đối chiếu với bài báo"; 1.141 speaker, 0 thiếu/trùng -->

Bản phát hành có 220.963 bản ghi của 1.141 người nói, chỉ bằng 65,13% số bản ghi trong bài báo. Chênh lệch lớn nhất là nhóm replay, chỉ còn 760 mẫu (1,32%), trong khi nhóm AP lại nhiều hơn bài báo. Ngoài ra, số mẫu VC bằng đúng số mẫu AP; cả 144 người nói có tấn công đều có số mẫu VC bằng số mẫu AP, và không có đường dẫn nào trùng giữa hai nhóm. Đồ án ghi nhận cấu trúc này như một đặc điểm quan sát được, không suy diễn nguyên nhân.

Tác giả bộ dữ liệu đã xác nhận qua thư điện tử rằng bản trên Hugging Face là phiên bản duy nhất được phát hành và phần dữ liệu thất lạc không thể khôi phục. Vì vậy đồ án dùng bản phát hành này làm dữ liệu chính, đồng thời giới hạn mọi kết luận trong phạm vi bản phát hành: không tuyên bố tái lập giao thức chính thức của VSASV, và kết quả trên nhóm replay chỉ mang tính mô tả.

<!-- nguồn: docs/decisions.md D015 (xác nhận của tác giả), D003 (giới hạn tuyên bố) -->

### 3.1.2 Tần số lấy mẫu và thời lượng

Kiểm tra trực tiếp dạng sóng của 68 phân mảnh dữ liệu tải về (34.782 phát ngôn) cho thấy một đặc điểm quan trọng: tần số lấy mẫu gốc gắn với loại phát ngôn. Toàn bộ mẫu VC có tần số lấy mẫu 40 kHz, còn bonafide, AP và replay đều ở 16 kHz (Bảng 3.2). Bảng chéo trên toàn bộ tập huấn luyện 15.885 mẫu và dev-full 38.777 mẫu cũng cho đúng kết quả này ở mức 100%. Mọi dạng sóng đều được đưa về 16 kHz trước khi dùng, nhưng phép hạ tần số từ 40 kHz có thể để lại dấu vết ở dải tần cao gắn với nhãn VC. Đây là nguy cơ đường tắt chính của bộ dữ liệu và được kiểm tra ở Chương 5.

Bảng 3.2 Tần số lấy mẫu gốc và thời lượng theo loại phát ngôn (68 phân mảnh, 34.782 phát ngôn)

| Loại phát ngôn | Tần số lấy mẫu | Số mẫu | Trung vị (s) | P95 (s) | Tổng (giờ) |
|---|---:|---:|---:|---:|---:|
| Bonafide | 16 kHz | 16.324 | 4,51 | 21,24 | 31,78 |
| VC | 40 kHz | 11.073 | 3,96 | 7,62 | 13,65 |
| AP | 16 kHz | 7.120 | 4,12 | 8,42 | 9,71 |
| Replay | 16 kHz | 265 | 3,07 | 4,80 | 0,24 |

<!-- nguồn: reports/audio_smoke_test.md mục "Phân bố sample rate" và "Thời lượng"; reports/shortcut_feature_audit.md "Bảng chéo sample rate gốc × lớp" (train 15.885, dev 38.777) -->

Thời lượng trung vị của các nhóm nằm trong khoảng 3–4,5 giây, nên đoạn chuẩn 4 giây giữ được phần lớn nội dung của mỗi phát ngôn. Bonafide có phân bố thời lượng dài hơn hẳn các nhóm giả mạo (P95 là 21,24 giây so với dưới 9 giây), nên độ dài cũng là một đặc điểm có thể gắn với nhãn; việc cắt mọi phát ngôn về cùng 4 giây hạn chế đường tắt này.

## 3.2 Giao thức chia tập theo người nói

Giao thức chính gồm ba tập huấn luyện (`closed_train`), phát triển (`closed_dev`) và kiểm thử (`closed_test`), chia độc lập theo người nói. Người nói được chia thành ba nhóm (strata) theo loại dữ liệu họ có: chỉ có tiếng nói thật, có tấn công VC và AP, và có replay. Trong mỗi nhóm, người nói được sắp xếp theo mã băm SHA-256 của chuỗi ghép hạt giống 2026, tên nhóm và mã người nói, rồi phân bổ theo tỷ lệ xấp xỉ 70/15/15 vào ba tập (Bảng 3.3). Cách sắp xếp theo mã băm cho kết quả xác định, không phụ thuộc thứ tự dòng trong tệp mô tả.

Bảng 3.3 Phân bổ người nói theo nhóm

| Nhóm người nói | Tổng | Huấn luyện | Phát triển | Kiểm thử |
|---|---:|---:|---:|---:|
| Chỉ có tiếng nói thật | 978 | 684 | 147 | 147 |
| Có VC và AP | 144 | 101 | 22 | 21 |
| Có replay | 19 | 13 | 3 | 3 |

Bảng 3.4 Quy mô ba tập chia theo người nói

| Tập | Số mẫu | Người nói | Bonafide | Spoof |
|---|---:|---:|---:|---:|
| Huấn luyện | 150.999 | 798 | 67.809 | 83.190 |
| Phát triển | 39.116 | 172 | 14.490 | 24.626 |
| Kiểm thử | 30.848 | 171 | 16.006 | 14.842 |

<!-- nguồn: reports/split_summary.md (seed 2026, strata, kết quả từng split) -->

Phép kiểm tra rò rỉ đối chiếu từng cặp tập theo mã người nói và tên tệp: không có người nói hay tệp nào xuất hiện đồng thời ở hai tập, và không có tệp lặp trong mỗi tập. Chia theo người nói ngăn mô hình đạt điểm cao nhờ ghi nhớ đặc điểm giọng của từng người, và buộc mô hình phải tổng quát hóa sang người nói chưa thấy khi huấn luyện.

<!-- nguồn: reports/leakage_check.md (ĐẠT, không phát hiện rò rỉ speaker/file) -->

Ngoài giao thức chính, đồ án cũng tạo các tập mở (open set), trong đó một loại tấn công được giữ ngoài tập huấn luyện để đánh giá tấn công chưa thấy. Sau khi đề tài được thu hẹp vào phát hiện nhị phân trên giao thức đóng, các tập mở thuộc phần tùy chọn và không được dùng cho kết quả của báo cáo. Tệp chia tập, hạt giống 2026 và cấu hình âm thanh được khóa và chỉ thay đổi khi có quyết định mới được ghi lại.

## 3.3 Phạm vi âm thanh truy cập được

Bản phát hành chia dữ liệu âm thanh thành 432 phân mảnh định dạng Parquet (shard). Do giới hạn dung lượng lưu trữ và thời gian GPU, đồ án không tải toàn bộ mà làm việc với các tập con có kiểm soát:

- **Nguồn huấn luyện:** 68 phân mảnh với 34.782 dạng sóng (khoảng 9,85 GiB). Mỗi phân mảnh được kiểm tra kích thước, mã băm, khả năng đọc và mức khớp với thông tin mô tả.
- **Nguồn đánh giá mở rộng:** 265 phân mảnh được nạp riêng, cho 69.964 bản ghi thuộc tập phát triển và kiểm thử trước khử trùng (mục 3.6).
- **Nguồn mở rộng tập huấn luyện:** các phân mảnh tải thêm cho thí nghiệm gấp đôi dữ liệu (mục 3.5).

Mọi kết quả trong báo cáo đều ghi rõ số mẫu và số phân mảnh thực dùng. Đồ án không gọi phần dữ liệu này là toàn bộ VSASV.

<!-- nguồn: reports/audio_smoke_test.md (68/432 shard, 34.782 utterance); reports/closed_eval_full_v1.md (265 shard, 69.964 mẫu) -->

## 3.4 Tập huấn luyện 15.885 mẫu và khử trùng nội dung

### 3.4.1 Phát hiện nội dung trùng

Khi băm lại toàn bộ 34.782 dạng sóng cục bộ bằng SHA-256 trên tần số lấy mẫu và toàn bộ giá trị mẫu, đồ án phát hiện 91 nhóm gồm 182 tệp bonafide có nội dung giống hệt nhau dù tên tệp khác nhau. Danh sách mẫu phiên bản đầu có 17 nhóm trùng đi qua ranh giới huấn luyện–phát triển. Như vậy, tách theo tên tệp và người nói là chưa đủ: cùng một bản ghi có thể xuất hiện ở cả hai tập, làm EER trên tập phát triển thấp một cách giả tạo. Ngoài ra có trường hợp cùng một dạng sóng được gán cho hai mã người nói khác nhau; khử trùng nội dung loại được rò rỉ trực tiếp nhưng không sửa được quan hệ giữa các mã người nói này, đây là giới hạn của bản phát hành.

<!-- nguồn: docs/decisions.md D017 (91 nhóm/182 file, 17 nhóm qua train/development) -->

### 3.4.2 Quy tắc khử trùng

Quy tắc khử trùng được áp dụng trước khi chọn mẫu:

- Mỗi nhóm nội dung trùng chỉ giữ một đại diện là tệp có giá trị SHA-256 của chuỗi `"2026|<tên tệp>"` nhỏ nhất; quy tắc này xác định và không ưu tiên thủ công tập nào.
- Mã băm nội dung được quản lý chung trên tập huấn luyện và phát triển, nên một nội dung chỉ có thể xuất hiện ở một tập.
- Sau khi tạo danh sách mẫu, toàn bộ dạng sóng được đọc và băm lại độc lập để xác nhận không còn trùng.

### 3.4.3 Danh sách 20.000 mẫu

Do thời gian GPU có hạn, đồ án chọn một danh sách 20.000 mẫu từ nguồn huấn luyện cục bộ theo hạn mức cố định cho từng loại phát ngôn (Bảng 3.5). Trong nhóm ứng viên thuộc tập huấn luyện và phát triển, 76 nhóm trùng bị phát hiện và 76 tệp bị loại; các vị trí bị loại được bù bằng tệp khác cùng loại.

Bảng 3.5 Danh sách 20.000 mẫu sau khử trùng

| Phần | Tổng | Bonafide | VC | AP | Replay |
|---|---:|---:|---:|---:|---:|
| Huấn luyện | 15.885 | 7.134 | 4.348 | 4.348 | 55 |
| Phát triển (dev cũ) | 4.115 | 1.524 | 1.289 | 1.289 | 13 |

<!-- nguồn: reports/development_manifest_20k_v2.md (quota, 76 nhóm, 66 shard, 184 speaker, 0 trùng) -->

Danh sách dùng 66 phân mảnh và 184 người nói, không có người nói chung giữa hai phần, không có tệp lặp và không có mã băm nội dung lặp. Phần huấn luyện 15.885 mẫu là **tập huấn luyện chính** của mọi mô hình trong đồ án. Quy mô này chỉ bằng khoảng 10,5% tập huấn luyện gốc (150.999 mẫu); đây là giới hạn cần nêu khi diễn giải kết quả và là lý do đồ án thực hiện thí nghiệm gấp đôi dữ liệu ở mục 3.5. Phần phát triển 4.115 mẫu chỉ được dùng ở giai đoạn đầu và đã được thay bằng tập phát triển mở rộng (mục 3.6).

## 3.5 Tập huấn luyện mở rộng gấp đôi (×2)

Để trả lời câu hỏi phụ SQ2 về ảnh hưởng của quy mô dữ liệu, đồ án tạo tập huấn luyện gấp đôi gồm 31.770 mẫu. Tập này giữ nguyên trọn 15.885 mẫu của tập ×1 ở phần đầu, theo đúng thứ tự cũ, và thêm 15.885 mẫu mới từ tập huấn luyện gốc theo cùng tỷ lệ loại phát ngôn (Bảng 3.6). Các ứng viên mới được khử trùng với tập ×1, với toàn bộ tập phát triển và kiểm thử mở rộng, và trong nội bộ trước khi chọn.

Bảng 3.6 Tập huấn luyện ×1 và ×2 theo loại phát ngôn

| Loại phát ngôn | ×1 | Phần thêm | ×2 |
|---|---:|---:|---:|
| Bonafide | 7.134 | 7.133 | 14.267 |
| VC | 4.348 | 4.349 | 8.697 |
| AP | 4.348 | 4.349 | 8.697 |
| Replay | 55 | 54 | 109 |
| **Tổng** | **15.885** | **15.885** | **31.770** |

<!-- nguồn: reports/development_manifest_scale2_v1.md mục 1 và 2 -->

Tập ×2 có 225 người nói (tăng từ 153 người nói của tập ×1) và dùng 89 phân mảnh. Phép kiểm tra độc lập băm lại 31.770/31.770 dạng sóng, cho 31.770 mã băm khác nhau, không trùng với tập phát triển và kiểm thử mở rộng, và không có người nói chung với tập phát triển. Cần lưu ý thí nghiệm ×2 thay đổi đồng thời số mẫu và số người nói huấn luyện, nên không tách được ảnh hưởng của hai yếu tố này.

## 3.6 Tập đánh giá mở rộng dev-full và test-full

Tập phát triển cũ chỉ có 4.115 mẫu, trong đó replay chỉ có 13 mẫu và nhóm VC đến từ ít người nói, chưa đủ để chọn mô hình ổn định. Vì vậy, trước khi có kết quả XLS-R, giao thức được mở rộng: tập dùng chọn mô hình (gọi là **dev-full**) và tập đánh giá cuối (gọi là **test-full**) là toàn bộ tập phát triển và tập kiểm thử gốc sau khử trùng, trong khi tập huấn luyện 15.885 mẫu giữ nguyên. Khử trùng được áp dụng theo thứ tự ưu tiên huấn luyện → phát triển → kiểm thử: mẫu trùng với tập đứng trước bị loại, và trong mỗi tập chỉ giữ một đại diện của mỗi nhóm trùng (Bảng 3.7). Không bù mẫu, để số mẫu bị loại chỉ là hệ quả của khử trùng chứ không phải chọn lọc theo kết quả.

Bảng 3.7 Tập đánh giá mở rộng sau khử trùng

| Tập | Dòng gốc | Giữ lại | Bonafide | VC | AP | Replay | Người nói | Mẫu bị loại (đều là bonafide) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| dev-full | 39.116 | 38.777 | 14.151 | 12.253 | 12.253 | 120 | 172 | 301 trùng nội bộ, 38 trùng với huấn luyện |
| test-full | 30.848 | 30.698 | 15.856 | 7.361 | 7.361 | 120 | 171 | 106 trùng nội bộ, 41 trùng với phát triển, 3 trùng với huấn luyện |

<!-- nguồn: reports/closed_eval_full_v1.md (D025) -->

Kết quả kiểm tra toàn vẹn:

- Mã băm nội dung trong mỗi tập là duy nhất; số trùng chéo huấn luyện–phát triển, huấn luyện–kiểm thử và phát triển–kiểm thử đều bằng 0.
- Không có người nói chung giữa tập huấn luyện, dev-full và test-full.
- Tỷ lệ mất mẫu của mọi loại phát ngôn đều dưới ngưỡng 5% đặt trước; mất nhiều nhất là bonafide của dev-full (2,34%). Số người nói của mọi loại giữ nguyên sau khử trùng.

Giới hạn: nhóm replay chỉ có 120 mẫu của 3 người nói ở mỗi tập, nên kết quả trên nhóm này chỉ được báo cáo riêng để mô tả, không dùng để kết luận. Nhóm VC và AP ở test-full đến từ 21 người nói, nên các chỉ số theo loại tấn công có độ bất định đáng kể theo người nói; đây là lý do đồ án báo cáo khoảng tin cậy bootstrap theo người nói.

## 3.7 Tiền xử lý âm thanh

### 3.7.1 Quy trình chung

Mọi mô hình dùng chung một quy trình tiền xử lý đã khóa trong cấu hình âm thanh của dự án (Hình 3.1). Âm thanh được đọc từ dữ liệu gốc, kiểm tra có đúng một kênh và chỉ chứa giá trị hữu hạn, lấy mẫu lại về 16 kHz bằng bộ lọc nội suy sinc giới hạn băng khi cần; sau đó áp dụng chính sách biên độ và tạo đoạn 4 giây gồm 64.000 mẫu trước khi đưa vào mô hình.

![Hình 3.1 Quy trình tiền xử lý âm thanh](../../docs/figures/hinh_2_1_tien_xu_ly_am_thanh.png)

- **Cắt đoạn:** khi huấn luyện, cắt ngẫu nhiên một đoạn 4 giây, có kiểm soát theo hạt giống và vòng huấn luyện để tái lập được; khi đánh giá và suy luận, cắt đoạn giữa (center crop). Phát ngôn ngắn hơn 4 giây được lặp lại rồi cắt (repeat-then-trim).
- **Chuẩn hóa về 16 kHz:** bảo đảm mọi mẫu có cùng băng thông danh nghĩa, tránh để mô hình đoán nhãn trực tiếp từ tần số lấy mẫu. Bước này không loại bỏ hoàn toàn rủi ro đường tắt, vì bộ lọc chống chồng phổ khi hạ tần số có thể để lại dấu vết gần 8 kHz.

<!-- nguồn: configs/audio.json (channels 1, bandlimited_sinc, random_crop/center_crop/repeat_then_trim), docs/audio_protocol.md -->

### 3.7.2 Chính sách biên độ

Khảo sát biên độ trên 2.558 dạng sóng cho thấy mức năng lượng trung bình bình phương (RMS) trung vị khác nhau giữa các nhóm: −21,29 dBFS với bonafide, −23,36 dBFS với AP, −23,91 dBFS với VC và −16,47 dBFS với replay. Do đó biên độ cũng là một nguy cơ đường tắt. Đồ án triển khai ba chính sách biên độ, áp dụng giống nhau cho mọi nhãn, mọi loại phát ngôn và mọi tập:

- **Giữ nguyên (none):** không thay đổi biên độ.
- **Chuẩn hóa theo đỉnh (peak):** nhân dạng sóng với hệ số $g = 0{,}95 / \max_n |x[n]|$ để giá trị tuyệt đối lớn nhất bằng 0,95.
- **Chuẩn hóa theo RMS:** đưa mức RMS về −25 dBFS với hệ số $g = 10^{(-25 - L_{\text{RMS}})/20}$, trong đó $L_{\text{RMS}} = 20 \log_{10} \sqrt{\tfrac{1}{N}\sum_n x[n]^2}$; nếu hệ số này làm đỉnh vượt 0,95 thì giảm vừa đủ để không cắt ngọn.

Ở cả hai chính sách chuẩn hóa, đoạn gần im lặng (RMS dưới −50 dBFS) không được khuếch đại. Biên độ được đo trên toàn bộ phát ngôn sau khi lấy mẫu lại và trước khi cắt đoạn. Chính sách được chọn bằng ba thí nghiệm thử trên tập phát triển với mô hình cơ sở (trình bày ở Chương 5); kết quả là chuẩn hóa theo đỉnh được khóa cho mọi mô hình. Số liệu khảo sát biên độ và tập kiểm thử không được dùng để chọn chính sách.

<!-- nguồn: docs/audio_protocol.md dòng 20 (RMS median theo nhóm), dòng 27–60 (định nghĩa policy); reports/amplitude_audit.md (2.558 mẫu); D022 (chọn peak) -->

## 3.8 Dữ liệu dạng sóng đóng gói

Các phép đo ban đầu cho thấy việc đọc và giải mã Parquet chiếm gần như toàn bộ thời gian của mỗi bước huấn luyện mô hình cơ sở trên Kaggle. Vì vậy dữ liệu được đóng gói thành một tệp dạng sóng liên tục để đọc trực tiếp:

- Dạng sóng lưu dạng số thực 32 bit, ở giai đoạn sau khi lấy mẫu lại về 16 kHz và trước chính sách biên độ, cắt đoạn; nhờ vậy mọi mô hình vẫn dùng đúng quy trình tiền xử lý ở mục 3.7.
- Mỗi tệp đóng gói có chỉ mục vị trí và mã băm cho từng mẫu, và được đọc bằng cơ chế ánh xạ tệp vào bộ nhớ (memory map).

Bảng 3.8 Quy mô dữ liệu dạng sóng đóng gói

| Gói dữ liệu | Danh sách mẫu | Số mẫu | Phân mảnh nguồn | Dung lượng |
|---|---|---:|---:|---:|
| train ×1 | Huấn luyện 15.885 mẫu | 15.885 | 57 | 5,39 GiB |
| train ×2 | Huấn luyện 31.770 mẫu | 31.770 | 89 | 11,29 GiB |
| dev-full | Phát triển mở rộng | 38.777 | 186 | 12,53 GiB |
| test-full | Kiểm thử mở rộng | 30.698 | 162 | 11,40 GiB |

<!-- nguồn: reports/packed_artifacts_v1.md; reports/packed_artifact_scale2_v1.md (waveforms.f32 11,291 GiB, 89 shard) -->

Phân mảnh có thể dùng chung giữa các gói, nên không cộng cột phân mảnh thành tổng. Dữ liệu đóng gói được đối chiếu với dữ liệu gốc qua đúng hàm nạp dữ liệu dùng khi huấn luyện, không phát hiện sai lệch trên phần đối chiếu được: train ×1 15.885/15.885 mẫu (100%), dev-full 7.035/38.777 mẫu (18,14%) và test-full 4.915/30.698 mẫu (16,01%). Phần còn lại của dev-full và test-full không còn bản gốc trên máy cục bộ, nên được bảo đảm bằng mã băm tính lúc nạp. Phép đối chiếu test-full chỉ kiểm dữ liệu, không chạy mô hình hay tính chỉ số.

<!-- nguồn: reports/packed_parity_train.md, packed_parity_dev-full.md, packed_parity_test-full.md -->

## 3.9 Nguyên tắc sử dụng tập kiểm thử

Để kết quả trên tập kiểm thử phản ánh đúng khả năng tổng quát hóa, đồ án áp dụng các nguyên tắc sau, được ghi thành quyết định trước khi đọc bất kỳ dữ liệu kiểm thử nào:

- **Không dùng test để lựa chọn:** tập kiểm thử không được dùng để chọn mô hình, trạng thái lưu, ngưỡng, chính sách biên độ hay quy mô dữ liệu. Mọi lựa chọn đều dựa trên dev-full.
- **Đăng ký trước:** danh sách mô hình được chấm, trạng thái lưu và ngưỡng của từng mô hình được ghi vào sổ đăng ký mô hình và đóng băng bằng mã băm. Giao thức chấm quy định trước các chỉ số, các phép so sánh ghép cặp, các điều kiện can thiệp băng tần và cách báo cáo nhóm replay.
- **Chấm một lần:** mỗi lượt chấm cần một tệp cấp phép riêng; cổng đánh giá tạo một tệp khóa trước khi mở dữ liệu kiểm thử và từ chối chạy lại nếu khóa đã tồn tại. Nếu phát hiện lỗi sau khi chấm, phải ghi nhận và lập quyết định riêng thay vì chấm lại tùy ý.
- **Ngưỡng cố định:** ngưỡng của mỗi mô hình là ngưỡng tại điểm EER trên dev-full, giữ nguyên khi chấm test.

Cổng đánh giá được mở ngày 30/11/2026, sau khi ba sổ đăng ký mô hình đã đóng băng: sổ chính gồm 9 mô hình (B0, X0, X1, mỗi loại ba hạt giống), sổ phụ X1R gồm 3 mô hình và sổ phụ thí nghiệm ×2 gồm 6 mô hình. Tổng cộng 18 mô hình được chấm trong 36 lượt (mô hình × điều kiện), mỗi lượt đủ 30.698 mẫu của test-full. Toàn bộ tệp khóa, tệp cấp phép và điểm số được sao lưu kèm mã băm để có thể kiểm lại.

<!-- nguồn: reports/gate01.md (mở cổng 30/11/2026, 3 config), reports/test_results_v1.md (18 mô hình, 36 lượt, 30.698 mẫu); D032, D035, D036 -->

## 3.10 Kết luận chương

Chương này đã trình bày dữ liệu và giao thức thực nghiệm của đồ án. Bản phát hành công khai của VSASV khác đáng kể so với bài báo, đặc biệt nhóm replay chỉ còn 1,32%, và tần số lấy mẫu gốc gắn với nhãn VC. Giao thức chia tập theo người nói kết hợp khử trùng nội dung bảo đảm không có người nói hay nội dung trùng giữa các tập. Mọi mô hình được huấn luyện trên cùng tập 15.885 mẫu (và 31.770 mẫu ở thí nghiệm ×2), chọn trên dev-full 38.777 mẫu và đánh giá một lần trên test-full 30.698 mẫu, với cùng quy trình tiền xử lý mono 16 kHz, đoạn 4 giây, chuẩn hóa theo đỉnh. Chương tiếp theo trình bày kiến trúc các mô hình và cách cài đặt hệ thống.
