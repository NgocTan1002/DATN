# Hướng dẫn thu dữ liệu và chạy phép thử định tính ngoài phân bố (OOD-01, D039)

## 1. Mục đích và phạm vi (D039)

Phép thử OOD-01 kiểm tra định tính phản ứng của chương trình minh họa (`app/inference.py`) trên một tập âm thanh nhỏ tự thu ngoài phân bố `VSASV-HF-public-snapshot-v1`, đặc biệt gồm cả tiếng nói tổng hợp (TTS) vốn không có trong VSASV.

**Phạm vi và giới hạn diễn giải:**
- Đây là **phép thử định tính hậu nghiệm**, **không phải EER**, không thay thế kết quả chính của D032, D035, D036 và **không dùng để chọn mô hình** hay chỉnh threshold.
- **Không suy rộng** kết quả thành tuyên bố phát hiện được TTS nói chung.
- Tập tự thu có quy mô nhỏ, ít người nói, không đại diện; các công cụ TTS chọn theo khả năng tiếp cận và điều kiện thu không kiểm soát chặt.
- Mốc hoàn thành dữ liệu: **trước 12/12/2026**; kết quả đưa vào mục **Giới hạn** của chương 5 (báo cáo mọi kết quả, kể cả bất lợi).

Ba mô hình được chấm lần lượt bằng nguyên pipeline demo (cửa sổ 4 s, bước 2 s, trung bình xác suất; threshold khóa tại EER dev-full của chính từng mô hình):
1. `scale2-X1-L8-lr3e-5-seed2027` (mô hình demo mặc định, lấy từ `reports/model_registry_scale2.json`)
2. `X1-L8-lr3e-5-seed2026` (lấy từ `reports/model_registry_v1.json`)
3. `X1-L8-lr3e-5-aug-seed2026` (X1A, lấy từ output X1A-02 theo D038)

## 2. Danh sách 10 câu cố định

Mỗi bản thu đọc hoặc tổng hợp đúng **một câu** trong 10 câu sau (`sentence_id` từ `1` đến `10`):

1. Hôm nay trời Hà Nội se lạnh, tôi đi làm sớm hơn mọi ngày.
2. Xin vui lòng xác nhận mã giao dịch gồm sáu chữ số.
3. Tôi muốn chuyển khoản hai triệu đồng cho tài khoản này.
4. Cuộc họp nhóm sẽ bắt đầu lúc ba giờ chiều thứ năm.
5. Bạn có thể nhắc lại địa chỉ giao hàng giúp tôi không?
6. Trường Đại học Thủy Lợi nằm trên đường Tây Sơn.
7. Mật khẩu của bạn sẽ hết hạn sau bảy ngày nữa.
8. Tôi đang nghiên cứu phát hiện tiếng nói giả mạo tiếng Việt.
9. Làm ơn gọi lại cho tôi sau mười lăm phút.
10. Cảm ơn quý khách đã sử dụng dịch vụ của chúng tôi.

## 3. Cơ cấu 4 nhóm dữ liệu

Lưu toàn bộ tệp âm thanh và tệp `metadata.csv` trong thư mục `data/raw/ood_probe_v1/`. Hỗ trợ các định dạng `.wav`, `.flac`, `.ogg`, `.mp3`.

| Nhóm (`group`) | Nhãn kỳ vọng (`expected`) | Nội dung & điều kiện | Quy mô gợi ý |
|---|---|---|---|
| **A** | `bonafide` | Giọng thật qua 3 điều kiện: `A1` điện thoại trong phòng yên tĩnh; `A2` micro laptop; `A3` điện thoại có ồn nền tự nhiên. | **30 tệp/người** (10 câu × 3 điều kiện), tối đa 3 người đã đồng ý (`S1`, `S2`, `S3`). |
| **B** | `spoof` | Tiếng nói tổng hợp (TTS) tiếng Việt từ **ít nhất 3 công cụ khác nhau**, có cả giọng **nam** và **nữ**. | **30–60 tệp**. |
| **C** | `spoof` | Replay: phát lại tệp nhóm `A1` qua loa laptop và thu lại bằng điện thoại. | **10–20 tệp**. |
| **D** *(tùy chọn)* | `bonafide` | Kênh nén: lấy tệp `A1` gửi qua tin nhắn thoại rồi tải về, hoặc xuất lại dạng `.mp3` 128 kbps. | **10 tệp**. |

## 4. Quy tắc thu và đạo đức dữ liệu

- **Thời lượng và giữ nguyên bản gốc:** mỗi tệp dài khoảng **3–10 giây**, chứa đúng **một câu**; **không cắt sửa khoảng lặng**, **không lọc nhiễu**, không chỉnh âm lượng thủ công.
- **Đồng thuận và ẩn danh:** chỉ thu giọng của người đã đồng ý tham gia; **không ghi tên thật** vào tên tệp hay `metadata.csv` (chỉ dùng mã `S1`, `S2`, `S3`…).
- **Nguồn âm thanh và bản quyền:** không dùng giọng người nổi tiếng hay giọng thu thập tự do từ Internet; tuân thủ điều khoản sử dụng của từng công cụ TTS.
- **Không chọn lọc hậu nghiệm:** sau khi thu xong phải chấm toàn bộ một lần; **không loại bỏ tệp** sau khi đã xem score (chỉ các tệp hỏng không giải mã được mới được script tự đưa vào danh sách `excluded`).

## 5. Quy ước đặt tên tệp và mẫu `metadata.csv`

### Gợi ý đặt tên tệp
- Nhóm A: `A1_S1_s03.wav`, `A2_S1_s03.wav`, `A3_S2_s05.wav`
- Nhóm B: `B_edge-hoaimy_s07.mp3`, `B_gtts-vi_s01.mp3`
- Nhóm C: `C_replay_S1_s03.wav`
- Nhóm D: `D_mp3-128k_S1_s03.mp3`

Có thể đặt trực tiếp trong `data/raw/ood_probe_v1/` hoặc chia thư mục con (ví dụ `A/A1_S1_s03.wav`), miễn là cột `file` trong `metadata.csv` ghi đúng đường dẫn tương đối tính từ `data/raw/ood_probe_v1/`. Mọi tệp âm thanh nằm trong thư mục đều phải được khai báo trong `metadata.csv`.

### Định dạng cột của `metadata.csv`

Tệp `data/raw/ood_probe_v1/metadata.csv` (mã hóa UTF-8) phải có **đúng 10 cột** theo thứ tự:

`file,group,expected,speaker,device,condition,engine,voice,sentence_id,note`

Quy tắc kiểm tra tự động của script:
- `group`: `A`, `B`, `C`, hoặc `D`.
- `expected`: `bonafide` (bắt buộc cho `A`, `D`) hoặc `spoof` (bắt buộc cho `B`, `C`).
- `speaker`: dạng `S1`, `S2`, `S3`… (không ghi tên thật; với nhóm `B` TTS có thể gán mã giả định như `S10`, `S11`… theo từng giọng TTS hoặc `S99` cho toàn bộ TTS).
- `sentence_id`: số nguyên từ `1` đến `10`.

### Mẫu `metadata.csv` (tiêu đề + 3 dòng ví dụ)

```csv
file,group,expected,speaker,device,condition,engine,voice,sentence_id,note
A1_S1_s03.wav,A,bonafide,S1,iphone13,A1_quiet,human,S1,3,phong kin khong quat
B_edge-hoaimy_s07.mp3,B,spoof,S10,none,tts_clean,edge_tts,vi-VN-HoaiMyNeural,7,mac dinh
C_replay_S1_s03.wav,C,spoof,S1,laptop_speaker_to_iphone13,replay,replay,S1,3,khoang cach 40cm
```

## 6. Lệnh kiểm tra và chạy chấm

Mở một cửa sổ PowerShell riêng tại thư mục gốc dự án:

```powershell
cd C:\Users\Admin\Documents\DoAnTTNT
$env:PYTHONIOENCODING="utf-8"
```

### Bước 1: Kiểm tra metadata và tệp trước (`--validate-only`)

Chạy bước này trước để chắc chắn không thiếu cột, không sai nhãn, không thiếu hoặc thừa tệp âm thanh (không nạp mô hình, chạy rất nhanh):

```powershell
.venv\Scripts\python.exe scripts\score_ood_probe.py --validate-only
```

### Bước 2: Chạy chấm đầy đủ 3 mô hình

Sau khi `--validate-only` báo hợp lệ, chạy lệnh chấm đầy đủ:

```powershell
.venv\Scripts\python.exe scripts\score_ood_probe.py
```

- Thời gian ước tính trên CPU: khoảng **15–20 phút** cho 150 tệp × 3 mô hình (nạp lần lượt từng mô hình và giải phóng trước khi nạp mô hình tiếp theo).
- Kết quả xuất ra tại:
  - `reports/ood_probe_v1.json`
  - `reports/ood_probe_v1.md`

## 7. Lưu ý Git và bảo mật dữ liệu

- Thư mục `data/raw/` đã nằm trong `.gitignore`; **không đưa các tệp audio tự thu vào Git** (`git add -f` bị cấm).
- Không trỏ `--data-dir` hay `--metadata` tới bất kỳ đường dẫn nào chứa `closed_test`.
