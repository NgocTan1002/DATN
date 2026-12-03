# Hướng dẫn cài đặt và sử dụng chương trình minh họa (Demo)

Chương trình minh họa nhận tệp âm thanh (`.wav`, `.flac`, `.ogg`, `.mp3`), chạy tiền xử lý đồng bộ với giao thức huấn luyện/đánh giá (`configs/audio.json`, `docs/audio_protocol.md`) và trả về xác suất tiếng nói giả mạo (`spoof`) cùng kết luận trên CPU, hoàn toàn ngoại tuyến.

## 1. Yêu cầu hệ thống và dữ liệu cục bộ

Chương trình không cài thêm thư viện ngoài môi trường dự án và không tải bất kỳ tài nguyên nào từ Internet khi chạy:

1. Đã tạo môi trường ảo `.venv` theo [hướng dẫn cài đặt môi trường](../cai_dat_moi_truong.md) và cài đủ các gói cho XLS-R (`torch`, `torchaudio`, `soundfile`, `numpy`, `transformers` trong `requirements-lock.txt` và `requirements-xlsr.txt`).
2. Có sẵn trọng số nền cục bộ tại `data/raw/xlsr/wav2vec2-xls-r-300m`.
3. Có sẵn checkpoint đã đăng ký với `status: "present"` trong `reports/model_registry_v1.json` hoặc `reports/model_registry_scale2.json`.

Kiểm tra nhanh môi trường và đơn vị kiểm thử demo:

```powershell
cd C:\Users\Admin\Documents\DoAnTTNT
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe -m unittest tests.test_demo_inference -v
```

## 2. Chạy giao diện web cục bộ

Khởi chạy máy chủ HTTP chuẩn (chỉ lắng nghe tại `127.0.0.1`, mặc định cổng `7860`):

```powershell
.venv\Scripts\python.exe -m app.server --port 7860
```

Sau khi màn hình hiển thị thông tin mô hình được chọn (`model_id`, `dev_eer`, `threshold`, `registry`) và dòng thông báo đang chạy, mở trình duyệt tại:

```text
http://127.0.0.1:7860
```

Trên giao diện web:
- Kéo thả hoặc chọn tệp âm thanh (`.wav`, `.flac`, `.ogg`, `.mp3`; tối đa 50 MB và tối đa 120 giây).
- Nghe lại âm thanh bằng trình phát tích hợp và nhấn **Phân tích**.
- Tệp tải lên được lưu tạm để giải mã và **xóa ngay** sau khi chấm xong.

## 3. Chạy qua dòng lệnh (CLI)

Chấm một hoặc nhiều tệp âm thanh và in kết quả JSON UTF-8 ra `stdout` (thông tin nạp mô hình in ra `stderr`):

```powershell
.venv\Scripts\python.exe -m app.cli path\to\audio.wav
```

Chấm nhiều tệp cùng lúc:

```powershell
.venv\Scripts\python.exe -m app.cli file1.wav file2.flac
```

## 4. Chọn và thay đổi mô hình (`--model-id`)

Mặc định, chương trình đọc `reports/model_registry_v1.json` và `reports/model_registry_scale2.json`, lọc các mô hình họ `X1` (không lowpass) có `status == "present"`, rồi chọn mô hình có `dev_eer` nhỏ nhất (hiện tại là `scale2-X1-L8-lr3e-5-seed2027` với `dev_eer = 0,2396%`, `threshold = 0,0578256079418`). Trước khi nạp trọng số, chương trình luôn kiểm tra SHA-256 của tệp checkpoint khớp với registry.

Để chọn một mô hình họ `X1` khác đã đăng ký, truyền `--model-id` cho cả web server hoặc CLI:

```powershell
.venv\Scripts\python.exe -m app.server --port 7860 --model-id X1-L8-lr3e-5-seed2028
.venv\Scripts\python.exe -m app.cli path\to\audio.wav --model-id X1-L8-lr3e-5-seed2028
```

Các mô hình thuộc họ `X1R` (cần bộ lọc lowpass 7 kHz), `B0` hoặc `X0` không được dùng cho demo.

## 5. Giải thích kết quả

- `file_score`: xác suất giả mạo toàn tệp (nằm trong `[0, 1]`), tính bằng trung bình xác suất `p_spoof` trên tất cả cửa sổ. Score càng cao tương ứng với bằng chứng giả mạo càng mạnh.
- `threshold`: ngưỡng quyết định cố định lấy từ `closed_dev` trong registry của mô hình đang dùng, không thay đổi theo tệp người dùng.
- `verdict`: `"Giả mạo"` nếu `file_score >= threshold`, ngược lại `"Thật"`.
- `window_scores`: danh sách các cửa sổ `(start_s, end_s, p_spoof)`. Với tệp `<= 4 giây` (64.000 mẫu ở 16 kHz), chương trình xử lý đúng 1 đoạn theo quy tắc evaluation (`repeat_then_trim` / `center_crop`). Với tệp `> 4 giây`, chương trình trượt cửa sổ `4,0 s` bước nhảy `2,0 s` và luôn thêm cửa sổ kết thúc tại cuối tệp nếu chưa phủ hết.
- `max_window`: cửa sổ có `p_spoof` cao nhất và vị trí trên timeline; **chỉ để tham khảo**, không dùng làm kết luận chính.
- `warnings`: cảnh báo khi âm thanh gần như im lặng (`near_silence`, RMS `< -50 dBFS`), khi đó chính sách `peak` giữ nguyên biên độ không khuếch đại và mô hình vẫn chấm điểm.

## 6. Giới hạn

- Kết quả chỉ áp dụng cho dữ liệu có đặc trưng tương tự tập `VSASV-HF-public-snapshot-v1` theo giao thức đóng (`closed protocol`); chương trình chỉ phục vụ minh họa nghiên cứu, **không phải công cụ giám định**.
- Thử nghiệm kiểm chứng lối tắt (`reports/shortcut_probe_sc02_scale2.md`) cho thấy mô hình X1 ×2 có dấu hiệu dựa vào khoảng lặng hoặc nền nhiễu; vì vậy tệp đã cắt khoảng lặng hoặc có nhiễu nền có thể bị chấm lệch.
- Giới hạn tải lên qua web là 50 MB và thời lượng tối đa là 120 giây để tránh treo CPU.
