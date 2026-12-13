# CHƯƠNG 6 CHƯƠNG TRÌNH MINH HỌA

Chương này trình bày chương trình minh họa của đồ án: mục tiêu và yêu cầu, kiến trúc, cách chọn mô hình, quy trình suy luận trên một tệp âm thanh bất kỳ, giao diện web và dòng lệnh, phép kiểm tra tương đương với quy trình đánh giá chính thức và các giới hạn khi sử dụng.

## 6.1 Mục tiêu và yêu cầu

Chương trình minh họa cho phép người dùng đưa vào một tệp âm thanh và nhận về xác suất tệp đó là tiếng nói giả mạo cùng kết luận "Thật" hoặc "Giả mạo". Các yêu cầu đặt ra:

- **Nhất quán với quy trình đánh giá:** dùng đúng tiền xử lý, mô hình và ngưỡng như khi chấm dev-full và test-full, để kết quả trên chương trình phản ánh đúng mô hình đã báo cáo ở Chương 5.
- **Mô hình chọn theo dev:** chỉ dùng mô hình trong sổ đăng ký, chọn theo EER dev-full; ngưỡng cố định lấy từ dev-full, không điều chỉnh theo tệp của người dùng.
- **Chạy ngoại tuyến trên CPU:** không tải tài nguyên từ Internet khi chạy, không cần GPU, dùng lại môi trường của dự án.
- **An toàn dữ liệu:** không đọc tập kiểm thử, chỉ lắng nghe trên máy cục bộ, xóa tệp tải lên ngay sau khi chấm.
- **Xử lý được tệp dài:** tệp dài hơn 4 giây được chấm theo cửa sổ trượt, kèm biểu đồ xác suất theo thời gian.

## 6.2 Kiến trúc chương trình

Chương trình gồm bốn thành phần (Bảng 6.1). Lõi suy luận được dùng chung cho cả giao diện web và dòng lệnh, và tái sử dụng trực tiếp các hàm tiền xử lý, chuẩn hóa và mô hình của mã nguồn huấn luyện, thay vì viết lại.

Bảng 6.1 Các thành phần của chương trình minh họa

| Thành phần | Tệp | Chức năng |
|---|---|---|
| Lõi suy luận | `app/inference.py` | Chọn mô hình từ sổ đăng ký, kiểm mã băm, nạp trọng số; giải mã âm thanh; tiền xử lý; chia cửa sổ; chấm điểm và tổng hợp kết quả |
| Giao diện dòng lệnh | `app/cli.py` | Chấm một hoặc nhiều tệp, in kết quả dạng JSON |
| Máy chủ web | `app/server.py` | Máy chủ HTTP chỉ lắng nghe tại 127.0.0.1 (mặc định cổng 7860); hai điểm cuối `GET /api/info` (thông tin mô hình) và `POST /api/predict` (chấm tệp tải lên) |
| Giao diện người dùng | `app/static/index.html` | Trang web tải tệp, nghe lại, hiển thị kết quả và biểu đồ xác suất theo cửa sổ |

<!-- nguồn: app/inference.py, app/cli.py, app/server.py (DEFAULT_HOST 127.0.0.1, routes /api/info, /api/predict), app/static/index.html -->

Hình 6.1 mô tả luồng xử lý từ tệp âm thanh đến kết luận; hai giao diện dùng chung một lõi suy luận.

![Hình 6.1 Luồng xử lý của chương trình minh họa](../../docs/figures/hinh_6_1_quy_trinh_minh_hoa.png)

<!-- nguồn: app/inference.py, app/server.py, app/cli.py; hình vẽ bằng .cache/claude_report_edit_20261213/make_hinh_6_1.py -->

## 6.3 Chọn mô hình và nạp trọng số

Khi khởi động, chương trình đọc sổ đăng ký chính và sổ đăng ký thí nghiệm ×2, chỉ giữ các mô hình họ X1 trên âm thanh gốc (gồm X1 ×1 và X1 ×2) có trạng thái lưu hiện diện, rồi chọn mô hình có EER dev-full thấp nhất. Mô hình được chọn mặc định là **X1 ×2 hạt giống 2027** (`scale2-X1-L8-lr3e-5-seed2027`), với EER dev-full 0,2396% và ngưỡng 0,0578. Người dùng có thể chọn một mô hình X1 khác trong sổ đăng ký bằng tham số `--model-id`.

<!-- nguồn: docs/guides/demo.md mục 4; reports/demo_parity.md (model ID, dev EER 0,002396, threshold 0,0578256079418); app/inference.py (_is_eligible_x1_entry, select_demo_model) -->

Các mô hình khác bị loại có chủ đích: X1R cần bộ lọc thông thấp 7 kHz ở đầu vào nên không dùng chung được quy trình tiền xử lý; B0 và X0 có EER cao hơn rõ rệt. Việc chọn hạt giống có EER dev thấp nhất chỉ dựa trên dev-full, không dùng kết quả test, nên phù hợp nguyên tắc ở mục 3.9; tuy vậy, EER dev của mô hình được chọn lạc quan hơn trung bình ba hạt giống (0,31%), và EER test của nó là 0,48%.

<!-- nguồn: reports/test_results_v1.md mục 1 (scale2-X1-L8-lr3e-5-seed2027: EER test 0,4793%) -->

Trước khi nạp trọng số, chương trình tính mã băm SHA-256 của tệp trạng thái lưu và so với giá trị trong sổ đăng ký; nếu không khớp, chương trình dừng với thông báo lỗi. Trọng số tiền huấn luyện XLS-R được nạp từ thư mục cục bộ đã cố định phiên bản, nên chương trình chạy hoàn toàn ngoại tuyến.

## 6.4 Quy trình suy luận

Với mỗi tệp âm thanh, lõi suy luận thực hiện các bước sau:

1. **Giải mã và kiểm tra:** hỗ trợ các định dạng `.wav`, `.flac`, `.ogg`, `.mp3`; từ chối tệp rỗng, tệp chứa giá trị không hữu hạn, tệp dài hơn 120 giây và mọi đường dẫn thuộc tập kiểm thử.
2. **Chuẩn hóa định dạng:** đưa về một kênh và lấy mẫu lại về 16 kHz bằng cùng hàm lấy mẫu lại của quy trình huấn luyện.
3. **Chuẩn hóa biên độ:** áp chính sách chuẩn hóa theo đỉnh trên toàn bộ tệp, như khi đánh giá. Nếu tệp gần như im lặng (RMS dưới −50 dBFS), biên độ được giữ nguyên và chương trình đưa ra cảnh báo.
4. **Chia đoạn:** tệp không dài hơn 4 giây được xử lý thành đúng một đoạn 64.000 mẫu theo quy tắc đánh giá (lặp rồi cắt nếu ngắn). Tệp dài hơn 4 giây được chia thành các cửa sổ 4 giây với bước nhảy 2 giây; nếu cửa sổ cuối chưa chạm cuối tệp, một cửa sổ kết thúc đúng tại cuối tệp được thêm vào.
5. **Chấm điểm:** mỗi đoạn được chuẩn hóa về trung bình 0, phương sai 1 (mục 4.3.1), đưa qua mô hình để lấy logit và xác suất $p_i = \sigma(z_i)$.
6. **Tổng hợp:** điểm của tệp là trung bình xác suất của các cửa sổ, $s = \frac{1}{W}\sum_{i=1}^{W} p_i$. Kết luận là "Giả mạo" nếu $s$ lớn hơn hoặc bằng ngưỡng dev-full, ngược lại là "Thật".

Kích thước cửa sổ, bước nhảy, quy tắc thêm cửa sổ cuối và cách tổng hợp bằng trung bình xác suất được khóa trong cấu hình âm thanh của dự án từ trước khi xây dựng chương trình, không chọn theo kết quả. Bảng 6.2 mô tả kết quả trả về.

<!-- nguồn: app/inference.py (decode_audio, preprocess_waveform_for_demo, make_windows, predict_file; MAX_DURATION_S 120); configs/audio.json (window_seconds 4.0, hop_seconds 2.0, include_final_window true, file_score_aggregation mean_window_probability) -->

Bảng 6.2 Các trường trong kết quả trả về

| Trường | Ý nghĩa |
|---|---|
| `file_score` | Xác suất giả mạo của cả tệp (trung bình xác suất các cửa sổ), trong [0, 1] |
| `threshold` | Ngưỡng quyết định cố định lấy từ dev-full của mô hình đang dùng |
| `verdict` | Kết luận "Giả mạo" hoặc "Thật" |
| `window_scores` | Danh sách cửa sổ gồm thời điểm bắt đầu, kết thúc và xác suất giả mạo |
| `max_window` | Cửa sổ có xác suất cao nhất, chỉ để tham khảo |
| `model_id`, `dev_eer` | Mô hình đang dùng và EER dev-full của mô hình |
| `sample_rate_goc`, `duration_s`, `n_windows` | Tần số lấy mẫu gốc, thời lượng, số cửa sổ |
| `warnings` | Cảnh báo, ví dụ âm thanh gần như im lặng |
| `processing_time_s` | Thời gian xử lý tệp |

<!-- nguồn: app/inference.py predict_file (khóa trả về); docs/guides/demo.md mục 5 -->

## 6.5 Giao diện sử dụng

### 6.5.1 Giao diện web

Người dùng khởi chạy máy chủ bằng lệnh `python -m app.server --port 7860` rồi mở trình duyệt tại `http://127.0.0.1:7860`. Trang web gồm ba phần:

1. **Tải tệp âm thanh:** kéo thả hoặc chọn tệp (tối đa 50 MB và 120 giây), nghe lại bằng trình phát tích hợp, nhấn "Phân tích".
2. **Thông tin mô hình và giao thức suy luận:** mô hình đang dùng, EER dev-full, ngưỡng, quy tắc cửa sổ; sau khi chấm hiển thị điểm của tệp và kết luận.
3. **Biểu đồ xác suất theo cửa sổ 4 giây:** xác suất giả mạo của từng cửa sổ theo thời gian, kèm đường ngưỡng, giúp quan sát đoạn nào của tệp bị mô hình nghi ngờ.

Trang web cũng hiển thị phần giới hạn sử dụng ngay trên giao diện. Tệp tải lên được lưu tạm để giải mã và bị xóa ngay sau khi chấm xong.

Hình 6.2 là kết quả chấm một tệp tiếng nói thật dài 4,04 giây: cả hai cửa sổ có xác suất giả mạo xấp xỉ 0, thấp hơn ngưỡng, và kết luận toàn tệp là "Thật".

![Hình 6.2 Giao diện web khi chấm một tệp tiếng nói thật](../../docs/figures/hinh_6_2_web_tep_that.png)

Hình 6.3 minh họa biểu đồ theo thời gian với một tệp dài 60 giây được ghép từ 30 giây tiếng nói thật và 30 giây tiếng nói chuyển đổi giọng. Khi nghe, hai nửa tệp khó phân biệt bằng tai, nhưng trong 29 cửa sổ, các cửa sổ thuộc nửa đầu có xác suất giả mạo xấp xỉ 0 và các cửa sổ thuộc nửa sau phần lớn xấp xỉ 1; điểm toàn tệp là 0,456, cao hơn ngưỡng nên kết luận là "Giả mạo". Biểu đồ giúp người dùng thấy đoạn nào của tệp bị mô hình nghi ngờ, thay vì chỉ nhận một kết luận chung.

![Hình 6.3 Giao diện web với một tệp dài nhiều cửa sổ](../../docs/figures/hinh_6_3_web_tep_dai.png)

<!-- nguồn: app/static/index.html (các tiêu đề h2 "1. Tải tệp âm thanh để kiểm tra", "2. Thông tin mô hình & giao thức suy luận", "3. Timeline xác suất giả mạo theo cửa sổ 4 giây", "Giới hạn"); app/server.py MAX_UPLOAD_BYTES 50 MB -->

### 6.5.2 Giao diện dòng lệnh

Giao diện dòng lệnh phục vụ chấm hàng loạt hoặc tích hợp vào quy trình khác:

```text
python -m app.cli tep1.wav tep2.flac [--model-id <mã mô hình>]
```

Kết quả của từng tệp được in ra dạng JSON với các trường ở Bảng 6.2; thông tin nạp mô hình được in riêng ra luồng lỗi để không lẫn với kết quả. Giao diện dòng lệnh cũng được dùng để chấm dữ liệu của phép thử ngoài phân bố (mục 5.10).

## 6.6 Kiểm tra tương đương và kiểm thử

**Kiểm tra tương đương.** Để bảo đảm chương trình cho cùng kết quả với quy trình đánh giá chính thức, 8 mẫu dev-full (4 bonafide, 4 AP, mỗi mẫu không dài hơn 4 giây) được chấm lại qua đúng đường suy luận của chương trình, từ giải mã tệp đến kết luận, rồi so với logit đã lưu khi đánh giá mô hình. Tiêu chí là tiêu chí tái tạo logit đã dùng cho cổng chấm test. Kết quả đạt 8/8 mẫu: chênh lệch logit lớn nhất 6,89·10⁻², xảy ra ở mẫu có xác suất giả mạo gần 1 (khoảng 0,9999996). Ở vùng này, điểm số lưu dạng số thực 32 bit chỉ phân biệt được các mức logit cách nhau khoảng 0,18, nên chênh lệch trên nằm trong dung sai và không phản ánh sai khác của mô hình; không mẫu nào đổi quyết định và không mẫu nào nằm sát ngưỡng.

<!-- nguồn: reports/demo_parity.md (8/8 đạt D034, max |Δlogit| 6,886826e-02, 0 đổi quyết định / 0 ngoài biên 0,05) -->

**Kiểm thử tự động.** Chương trình có 13 kiểm thử đơn vị, bao gồm chọn mô hình và từ chối mô hình không hợp lệ, kiểm mã băm, chia cửa sổ cho tệp ngắn và dài, cảnh báo âm thanh gần im lặng, từ chối đường dẫn tập kiểm thử, định dạng không hỗ trợ và tệp quá dài. Toàn bộ bộ kiểm thử của dự án, gồm cả các kiểm thử này, chạy đạt ở lần gần nhất (639 kiểm thử, mục 4.9). Giao diện dòng lệnh và máy chủ web ở cổng 7860 đã được chạy thử thành công.

<!-- nguồn: tests/test_demo_inference.py (13 hàm test); docs/current_state.md "DEMO-01 (03/12/2026)": 13/13 test mới, suite 626/626 lúc đó, CLI & HTTP 7860 đạt; suite 639 ngày 09/12: .cache/claude_report_edit_20261209/suite.log -->

**An toàn.** Máy chủ chỉ lắng nghe tại 127.0.0.1 nên không truy cập được từ máy khác; mọi đường dẫn chứa tập kiểm thử bị từ chối ở cả lõi suy luận và máy chủ; kích thước và thời lượng tệp tải lên bị giới hạn để tránh treo CPU.

## 6.7 Giới hạn

- **Phạm vi dữ liệu:** mô hình được huấn luyện và đánh giá trên bản phát hành công khai của VSASV. Kết quả chỉ đáng tin với âm thanh có đặc điểm tương tự; chương trình phục vụ minh họa nghiên cứu, **không phải công cụ giám định**.
- **Đường tắt khoảng lặng và nền nhiễu:** mô hình mặc định là X1 ×2, mô hình có mức phụ thuộc mạnh nhất vào khoảng lặng và nền nhiễu trong phép thử SC-02 (mục 5.8.2). Tệp đã cắt khoảng lặng, tệp có nhiễu nền, hoặc tiếng nói thật thu trong phòng yên tĩnh có thể bị chấm lệch. Người dùng có thể chuyển sang X1 ×1 bằng `--model-id` để đối chiếu.
- **Tổng hợp cho tệp dài:** kiểm tra tương đương chỉ áp dụng cho tệp không dài hơn 4 giây, nơi chương trình trùng hoàn toàn với quy trình đánh giá. Với tệp dài, việc lấy trung bình xác suất các cửa sổ là quy tắc đã khóa trước nhưng chưa được đánh giá định lượng, vì dev-full và test-full chỉ được chấm bằng một đoạn giữa 4 giây; ngưỡng dev có thể không còn tối ưu cho điểm trung bình nhiều cửa sổ.
- **Tấn công chưa thấy:** mô hình chưa từng thấy tiếng nói TTS hiện đại hay các điều kiện kênh truyền khác; hành vi trên các dữ liệu này chỉ được quan sát định tính ở mục 5.10. Trong phép thử đó, mô hình mặc định báo nhầm 5/40 tệp tiếng nói thật và bỏ sót 9/10 tệp phát lại qua loa máy tính xách tay, nên kết quả "Thật" của chương trình không loại trừ khả năng âm thanh đã bị phát lại.
- **Hiệu năng:** chương trình chạy XLS-R 300M trên CPU, nên thời gian xử lý tăng theo độ dài tệp (khoảng một lượt chạy mô hình cho mỗi 2 giây âm thanh).

## 6.8 Kết luận chương

Chương này đã trình bày chương trình minh họa chạy ngoại tuyến trên CPU với giao diện web và dòng lệnh. Chương trình dùng mô hình X1 ×2 có EER dev-full thấp nhất trong sổ đăng ký, kiểm mã băm trước khi nạp, dùng đúng tiền xử lý và ngưỡng của quy trình đánh giá, và xử lý tệp dài bằng cửa sổ trượt 4 giây với bước 2 giây. Phép kiểm tra tương đương trên 8 mẫu dev-full xác nhận chương trình cho cùng quyết định với quy trình chính thức. Giới hạn quan trọng nhất là mô hình vẫn phụ thuộc một phần vào khoảng lặng và nền nhiễu của dữ liệu, nên kết quả trên âm thanh ngoài phân bố cần được diễn giải thận trọng.
