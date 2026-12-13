# PHỤ LỤC

<!-- Các bảng PL 1–PL 3 được sinh bằng script từ reports/*.json và docs/decisions.md, không chép tay. Script: lưu kèm ở bước dựng .docx. -->

## Phụ lục 1. Kết quả từng lượt chấm trên tập kiểm thử

Bảng dưới đây liệt kê đủ 36 lượt chấm (18 mô hình × điều kiện) trên test-full 30.698 mẫu, 162 phân mảnh, 171 người nói. Ngưỡng của mỗi lượt là ngưỡng tại điểm EER trên dev-full của chính mô hình đó; EER theo loại tấn công dùng chung tập bonafide và ngưỡng EER riêng của nhóm. Nhóm replay (120 mẫu) chỉ mang tính mô tả.

Bảng PL1.1 Kết quả 36 lượt chấm trên test-full

| Mã mô hình | Điều kiện | EER test | EER dev | ROC-AUC | Macro-F1 | FPR | FNR | EER VC | EER AP | EER replay (mô tả) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0-v2-seed2026 | Gốc | 10,80% | 8,23% | 0,9650 | 0,8909 | 5,25% | 16,79% | 15,00% | 0,63% | 3,10% |
| B0-v2-seed2026 | Chu trình 16→40→16 kHz | 14,47% | 8,23% | 0,9428 | 0,8569 | 11,92% | 16,79% | 20,28% | 1,36% | 6,28% |
| B0-v2-seed2026 | Lọc 7 kHz | 22,22% | 8,23% | 0,8653 | 0,6195 | 4,06% | 65,79% | 12,99% | 26,84% | 13,46% |
| B0-v2-seed2026 | Lọc 4 kHz | 52,18% | 8,23% | 0,4724 | 0,4119 | 0,11% | 93,15% | 21,78% | 87,00% | 31,93% |
| B0-v2-seed2027 | Gốc | 9,02% | 8,26% | 0,9701 | 0,9001 | 3,08% | 17,17% | 12,44% | 0,59% | 3,33% |
| B0-v2-seed2027 | Chu trình 16→40→16 kHz | 14,85% | 8,26% | 0,9366 | 0,8542 | 12,06% | 17,17% | 21,01% | 1,58% | 8,32% |
| B0-v2-seed2027 | Lọc 7 kHz | 15,67% | 8,26% | 0,9162 | 0,8261 | 8,59% | 26,30% | 19,88% | 11,28% | 16,35% |
| B0-v2-seed2027 | Lọc 4 kHz | 43,18% | 8,26% | 0,6553 | 0,4883 | 1,19% | 84,50% | 24,29% | 50,96% | 10,90% |
| B0-v2-seed2028 | Gốc | 10,13% | 7,93% | 0,9711 | 0,8980 | 5,32% | 15,29% | 13,96% | 0,68% | 2,83% |
| B0-v2-seed2028 | Chu trình 16→40→16 kHz | 14,61% | 7,93% | 0,9448 | 0,8543 | 13,87% | 15,29% | 20,38% | 1,75% | 7,44% |
| B0-v2-seed2028 | Lọc 7 kHz | 15,91% | 7,93% | 0,9355 | 0,8402 | 13,35% | 18,69% | 21,44% | 5,52% | 16,79% |
| B0-v2-seed2028 | Lọc 4 kHz | 52,77% | 7,93% | 0,4620 | 0,4449 | 0,06% | 89,75% | 22,76% | 87,94% | 26,12% |
| X0-seed2026 | Gốc | 3,75% | 4,20% | 0,9934 | 0,9622 | 2,50% | 5,13% | 5,56% | 1,17% | 7,58% |
| X0-seed2027 | Gốc | 3,72% | 4,30% | 0,9937 | 0,9631 | 2,66% | 4,78% | 5,47% | 0,95% | 8,06% |
| X0-seed2028 | Gốc | 3,87% | 4,79% | 0,9933 | 0,9618 | 2,94% | 4,75% | 5,44% | 1,03% | 9,89% |
| X1-L8-lr3e-5-seed2026 | Gốc | 0,95% | 0,82% | 0,9987 | 0,9891 | 1,38% | 0,77% | 1,45% | 0,23% | 1,86% |
| X1-L8-lr3e-5-seed2026 | Chu trình 16→40→16 kHz | 1,03% | 0,82% | 0,9986 | 0,9879 | 1,61% | 0,77% | 1,55% | 0,25% | 2,03% |
| X1-L8-lr3e-5-seed2026 | Lọc 7 kHz | 0,93% | 0,82% | 0,9990 | 0,9875 | 1,94% | 0,51% | 1,32% | 0,47% | 2,40% |
| X1-L8-lr3e-5-seed2026 | Lọc 4 kHz | 1,17% | 0,82% | 0,9993 | 0,9839 | 2,73% | 0,41% | 1,10% | 1,22% | 2,50% |
| X1-L8-lr3e-5-seed2027 | Gốc | 1,05% | 0,84% | 0,9984 | 0,9896 | 1,14% | 0,92% | 1,34% | 0,43% | 1,34% |
| X1-L8-lr3e-5-seed2027 | Chu trình 16→40→16 kHz | 1,14% | 0,84% | 0,9982 | 0,9884 | 1,39% | 0,92% | 1,48% | 0,49% | 1,59% |
| X1-L8-lr3e-5-seed2027 | Lọc 7 kHz | 1,17% | 0,84% | 0,9979 | 0,9877 | 1,77% | 0,65% | 1,47% | 0,77% | 1,67% |
| X1-L8-lr3e-5-seed2027 | Lọc 4 kHz | 1,41% | 0,84% | 0,9972 | 0,9838 | 2,62% | 0,55% | 1,28% | 1,51% | 1,73% |
| X1-L8-lr3e-5-seed2028 | Gốc | 0,86% | 0,67% | 0,9995 | 0,9915 | 0,86% | 0,85% | 1,10% | 0,30% | 2,50% |
| X1-L8-lr3e-5-seed2028 | Chu trình 16→40→16 kHz | 1,00% | 0,67% | 0,9995 | 0,9900 | 1,14% | 0,85% | 1,26% | 0,35% | 2,66% |
| X1-L8-lr3e-5-seed2028 | Lọc 7 kHz | 0,99% | 0,67% | 0,9995 | 0,9892 | 1,52% | 0,61% | 1,20% | 0,57% | 3,57% |
| X1-L8-lr3e-5-seed2028 | Lọc 4 kHz | 1,26% | 0,67% | 0,9992 | 0,9854 | 2,25% | 0,62% | 1,20% | 1,29% | 3,99% |
| X1-L8-lr3e-5-lp7k-seed2026 | Lọc 7 kHz | 0,76% | 0,86% | 0,9952 | 0,9922 | 0,84% | 0,71% | 1,22% | 0,22% | 3,33% |
| X1-L8-lr3e-5-lp7k-seed2027 | Lọc 7 kHz | 0,88% | 0,92% | 0,9995 | 0,9913 | 0,81% | 0,94% | 1,15% | 0,41% | 2,64% |
| X1-L8-lr3e-5-lp7k-seed2028 | Lọc 7 kHz | 1,02% | 0,92% | 0,9987 | 0,9888 | 0,81% | 1,46% | 1,36% | 0,11% | 5,00% |
| scale2-B0-v2-seed2026 | Gốc | 7,42% | 9,02% | 0,9743 | 0,9219 | 5,24% | 10,50% | 10,03% | 1,29% | 4,47% |
| scale2-B0-v2-seed2027 | Gốc | 4,73% | 7,77% | 0,9846 | 0,9537 | 3,70% | 5,61% | 7,28% | 0,87% | 4,17% |
| scale2-B0-v2-seed2028 | Gốc | 6,68% | 8,29% | 0,9824 | 0,9334 | 4,17% | 9,28% | 9,56% | 0,23% | 6,67% |
| scale2-X1-L8-lr3e-5-seed2026 | Gốc | 0,54% | 0,30% | 0,9997 | 0,9946 | 0,45% | 0,63% | 0,63% | 0,14% | 2,70% |
| scale2-X1-L8-lr3e-5-seed2027 | Gốc | 0,48% | 0,24% | 0,9999 | 0,9943 | 0,28% | 0,88% | 0,65% | 0,12% | 1,59% |
| scale2-X1-L8-lr3e-5-seed2028 | Gốc | 0,46% | 0,40% | 0,9998 | 0,9954 | 0,46% | 0,46% | 0,62% | 0,14% | 2,77% |
<!-- sinh từ reports/test_results_v1.json (36 lượt) -->

## Phụ lục 2. Sổ đăng ký mô hình

Ba sổ đăng ký được đóng băng trước khi mở cổng chấm test ngày 30/11/2026. Mỗi mục ghi trạng thái lưu được chọn trên dev-full, ngưỡng dev và mã băm SHA-256 của tệp trạng thái lưu; chương trình chấm test và chương trình minh họa đều kiểm mã băm này trước khi nạp. Bảng chỉ in 16 ký tự đầu của mã băm; giá trị đầy đủ nằm trong các tệp `reports/model_registry_*.json`.

Bảng PL2.1 Các mô hình trong ba sổ đăng ký

| Mã mô hình | Sổ | Hạt giống | Epoch tốt nhất | Mẫu huấn luyện | EER dev-full | Ngưỡng dev | SHA-256 trạng thái lưu (16 ký tự đầu) |
|---|---|---:|---:|---:|---:|---:|---|
| B0-v2-seed2026 | Chính | 2026 | 3 | 15.885 | 8,2256% | 0,00996024 | `af2ef55f45608ce1` |
| B0-v2-seed2027 | Chính | 2027 | 3 | 15.885 | 8,2636% | 0,145916 | `fcd074eb7d9693c1` |
| B0-v2-seed2028 | Chính | 2028 | 3 | 15.885 | 7,9288% | 0,000255035 | `0ddd51c74e781a94` |
| X0-seed2026 | Chính | 2026 | 10 | 15.885 | 4,1988% | 0,380554 | `782b1e01e87c687c` |
| X0-seed2027 | Chính | 2027 | 10 | 15.885 | 4,3036% | 0,565132 | `8abb0823ec9a6742` |
| X0-seed2028 | Chính | 2028 | 10 | 15.885 | 4,7912% | 0,548801 | `e25fc2203b40b84e` |
| X1-L8-lr3e-5-seed2026 | Chính | 2026 | 2 | 15.885 | 0,8162% | 0,000157672 | `d4a60373a88e0e72` |
| X1-L8-lr3e-5-seed2027 | Chính | 2027 | 8 | 15.885 | 0,8409% | 0,312245 | `4d37359c4941ea8b` |
| X1-L8-lr3e-5-seed2028 | Chính | 2028 | 5 | 15.885 | 0,6660% | 0,126886 | `e7ede49f5389223e` |
| X1-L8-lr3e-5-lp7k-seed2026 | X1R | 2026 | 8 | 15.885 | 0,8568% | 1,31292e-06 | `1eba926cc391fac9` |
| X1-L8-lr3e-5-lp7k-seed2027 | X1R | 2027 | 6 | 15.885 | 0,9177% | 0,00121282 | `a33ac5df303824ff` |
| X1-L8-lr3e-5-lp7k-seed2028 | X1R | 2028 | 6 | 15.885 | 0,9218% | 0,829033 | `0fb9a9f76a8a149b` |
| scale2-B0-v2-seed2026 | ×2 | 2026 | 1 | 31.770 | 9,0170% | 0,0520943 | `2625b90eef4751ec` |
| scale2-B0-v2-seed2027 | ×2 | 2027 | 5 | 31.770 | 7,7682% | 0,00642186 | `0fad2b746eb969cf` |
| scale2-B0-v2-seed2028 | ×2 | 2028 | 4 | 31.770 | 8,2880% | 3,27324e-05 | `45b89b187fc97dcf` |
| scale2-X1-L8-lr3e-5-seed2026 | ×2 | 2026 | 6 | 31.770 | 0,3046% | 0,39679 | `36e4cb21dee17bb5` |
| scale2-X1-L8-lr3e-5-seed2027 | ×2 | 2027 | 6 | 31.770 | 0,2396% | 0,0578256 | `a9ed12b3cdb3805f` |
| scale2-X1-L8-lr3e-5-seed2028 | ×2 | 2028 | 2 | 31.770 | 0,3980% | 0,0753727 | `195a8c7be547b2ef` |
<!-- sinh từ reports/model_registry_v1.json, model_registry_x1r.json, model_registry_scale2.json; SHA lấy bằng script -->

## Phụ lục 3. Danh sách quyết định giao thức

Mọi thay đổi về dữ liệu, mô hình, chỉ số hay quy trình đều được ghi thành quyết định có mã số trong `docs/decisions.md`, kèm bối cảnh, lý do, giới hạn và phạm vi áp dụng. Quyết định sau có thể thay thế một phần quyết định trước nhưng không xóa quyết định cũ. Bảng dưới đây liệt kê tiêu đề các quyết định.

Bảng PL3.1 Danh sách quyết định D001–D039

| Mã | Ngày | Nội dung |
|---|---|---|
| D001 | 01/09/2026 | Chọn VSASV làm dữ liệu chính |
| D002 | 01/09/2026 | Chốt bài toán nhị phân |
| D003 | 01/09/2026 | Giới hạn tuyên bố về unseen attack |
| D004 | 01/09/2026 | Dữ liệu và khả năng tái lập |
| D005 | 01/09/2026 | Cổng chất lượng trước huấn luyện |
| D006 | 22/09/2026 | Khóa split protocol phiên bản 1 |
| D007 | 24/09/2026 | Khóa giao thức âm thanh phiên bản 1 |
| D008 | 25/09/2026 | Thu hẹp đề tài vào phát hiện nhị phân |
| D009 | 25/09/2026 | Khóa thêm ba mốc triển khai |
| D010 | 28/09/2026 | Xác nhận tên đề tài chính thức |
| D011 | 28/09/2026 | Hoàn thành giai đoạn đề cương |
| D012 | 28/09/2026 | Khóa đặc tả ứng viên chính sách biên độ |
| D013 | 01/10/2026 | Dùng LCNN tối thiểu có Max-Feature-Map cho cổng kỹ thuật B0 |
| D014 | 02/10/2026 | Giữ DataLoader batch 8, không dùng worker phụ cho chặng B0 kế tiếp |
| D015 | 02/10/2026 | Ghi nhận trạng thái bản phát hành công khai VSASV trên Hugging Face |
| D016 | 07/10/2026 | Khóa development manifest 20.000 mẫu phiên bản 1 |
| D017 | 09/10/2026 | Khử trùng nội dung và tạo development manifest phiên bản 2 |
| D018 | 12/10/2026 | Chọn Kaggle làm môi trường GPU chính |
| D019 | 12/10/2026 | Khóa quy tắc pilot B0, threshold và early stopping |
| D020 | 20/10/2026 | Khóa ngân sách vận hành cho ba pilot B0 |
| D021 | 22/10/2026 | Chuẩn bị kỹ thuật XLS-R trong lúc chờ pilot B0 |
| D022 | 23/10/2026 | Chọn amplitude policy peak theo ba pilot B0 |
| D023 | 23/10/2026 | Khóa đặc tả B0 đầy đủ có ngân sách giới hạn trên manifest 20k |
| D024 | 30/10/2026 | So sánh ghép cặp normalization waveform cho XLS-R bằng development |
| D025 | 02/11/2026 | Mở rộng và khóa tập đánh giá (dev-full, test-full) trước khi có metric mới |
| D026 | 02/11/2026 | Thay pilot normalization D024, phương án X1 theo bậc và mốc kết quả mô hình |
| D027 | 02/11/2026 | Sửa LFCC tính riêng từng mẫu và huấn luyện lại B0 (B0 v2) |
| D028 | 03/11/2026 | Chốt bậc A, ngân sách epoch chung và cấu hình huấn luyện XLS-R sau T14 |
| D029 | 05/11/2026 | Ghi riêng cấu hình và trạng thái hiệu lực LayerDrop/SpecAugment XLS-R |
| D030 | 06/11/2026 | Đăng ký trước tiêu chí nâng trần epoch cho XLS-R |
| D031 | 09/11/2026 | Kết quả band-limit ablation T19b và cách diễn giải |
| D032 | 09/11/2026 | Đăng ký trước giao thức chấm test-full |
| D033 | 10/11/2026 | Chạy 2 GPU song song trên Kaggle và dùng Colab Google AI Pro làm môi trường GPU bổ sung |
| D034 | 13/11/2026 | Sửa tiêu chí tái tạo logit của T22 cho score lưu dạng float32 |
| D035 | 13/11/2026 | Biến thể X1 lọc thông thấp 7 kHz để đo mức phụ thuộc vào dải cao (X1R) |
| D036 | 15/11/2026 | Thí nghiệm mở rộng train ×2 cho X1 cuối và B0 v2 (scale2) |
| D037 | 18/11/2026 | Scale2 chạy trước với hạn chót 07/12, chấm test XLS-R trên Colab L4 |
| D038 | 02/12/2026 | Biến thể X1 có tăng cường khoảng lặng và nền nhiễu (X1A), thí nghiệm khám phá trên dev |
| D039 | 03/12/2026 | Phép thử định tính ngoài phân bố (OOD-01) cho chương trình minh họa và giới hạn tổng quát hóa |
<!-- sinh từ tiêu đề docs/decisions.md -->

## Phụ lục 4. Cấu trúc mã nguồn

Bảng PL4.1 Cấu trúc thư mục chính của dự án

| Thư mục / tệp | Nội dung |
|---|---|
| `src/data/` | Đọc dữ liệu VSASV và dữ liệu đóng gói (`vsasv.py`, `packed.py`), chia đoạn (`segment.py`), chính sách biên độ (`amplitude.py`), mã băm nội dung (`content_hash.py`), chuẩn hóa đầu vào XLS-R (`xlsr.py`) |
| `src/models/` | Mô hình cơ sở LFCC–LCNN (`lfcc_lcnn.py`) và XLS-R kết hợp bộ phân loại (`xlsr.py`) |
| `src/metrics/` | EER (`eer.py`), chỉ số phân loại (`classification.py`), bootstrap theo người nói và ghép cặp (`bootstrap.py`), đánh giá (`evaluation.py`) |
| `src/training/` | Vòng huấn luyện đầy đủ (`full_training.py`), bộ lấy mẫu có thể tiếp tục (`sampler.py`), trạng thái lưu (`checkpoint.py`, `xlsr_checkpoint.py`) |
| `scripts/` | Các chương trình chạy từng bước: chia tập (`make_splits.py`), tạo danh sách mẫu (`make_development_manifest.py`, `make_evaluation_manifest.py`, `build_scale2_manifest.py`), đóng gói (`build_packed_artifacts.py`), kiểm tra (`check_leakage.py`, `check_packed_parity.py`), huấn luyện B0 (`train_b0_full.py`), sổ đăng ký (`build_model_registry.py`), chấm và tổng hợp (`evaluate_full_split.py`, `summarize_test_results.py`, `paired_bootstrap_compare.py`), phân tích (`analyze_errors.py`, `analyze_highband_spectrum.py`, `audit_shortcut_features.py`, `probe_shortcut_*.py`), chương trình minh họa (`check_demo_parity.py`, `score_ood_probe.py`) |
| `app/` | Chương trình minh họa: lõi suy luận, dòng lệnh, máy chủ web và giao diện |
| `configs/` | Cấu hình âm thanh (`audio.json`, đã khóa), mô hình (`lfcc_lcnn.json`), huấn luyện B0 (`b0_v2_training*.json`), giao thức chấm test (`test_evaluation*.json`) |
| `data/splits/`, `data/manifests/` | Tệp chia tập theo người nói và danh sách mẫu (đã khóa, có mã băm) |
| `reports/` | Báo cáo JSON và Markdown do script sinh ra; mọi số liệu trong báo cáo đồ án lấy từ đây |
| `tests/` | Bộ kiểm thử tự động (639 kiểm thử ở lần chạy toàn phần ngày 09/12/2026) |
| `docs/` | Giao thức âm thanh và chia tập, danh sách quyết định (`decisions.md`), hướng dẫn vận hành (`guides/`) |

Phần huấn luyện XLS-R trên Kaggle được phát triển trên một nhánh riêng của cùng kho mã và đóng gói kèm bản kê mã băm từng tệp cho mỗi phiên GPU. Dữ liệu âm thanh, dữ liệu đóng gói, trạng thái lưu mô hình và tệp kết quả lớn không nằm trong kho mã mà được sao lưu riêng kèm mã băm.

## Phụ lục 5. Hướng dẫn chạy lại

Các lệnh dưới đây chạy trong thư mục gốc của dự án, sau khi tạo môi trường theo `docs/cai_dat_moi_truong.md`.

Kiểm tra môi trường và toàn bộ kiểm thử:

```text
python scripts/verify_environment.py
python -m unittest discover -s tests -v
```

Kiểm tra rò rỉ dữ liệu và bộ đọc dữ liệu:

```text
python scripts/check_leakage.py
python scripts/smoke_test_dataset_loader.py
```

Chương trình minh họa (cần trọng số XLS-R cục bộ và trạng thái lưu đã đăng ký):

```text
python -m app.server --port 7860
python -m app.cli duong_dan_tep.wav
```

Các bước tải dữ liệu, đóng gói, huấn luyện B0 trên CPU, huấn luyện XLS-R trên Kaggle và chấm test được mô tả chi tiết trong `docs/guides/` (ví dụ `quy_trinh_tai_va_xac_minh_du_lieu_vsasv.md`, `b0_full_training.md`, `kaggle_cli_workflow.md`, `colab_test_scoring_t4.md`, `b0_test_scoring_cpu.md`, `demo.md`). Tập kiểm thử đã được chấm và cổng chấm đã khóa từng lượt; chạy lại chương trình chấm test sẽ bị từ chối theo thiết kế.
