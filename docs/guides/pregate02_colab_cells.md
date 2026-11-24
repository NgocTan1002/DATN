# Các ô Colab chạy thử dev-full bằng cấp phép (PREGATE-02, D037 mục 6 điều kiện 4)

Tài liệu này dùng để chạy thử `scripts/evaluate_full_split.py --permit ... --device cuda` trên Google Colab L4 với mô hình `X1-L8-lr3e-5-seed2026` (`configs/test_evaluation.json`, điều kiện `original`, toàn bộ `dev-full` **38.777** mẫu). Sau khi commit bản sửa **PREGATE-02-FIX2**, thư mục source snapshot trên Drive sẽ được cập nhật sang `source_<hash commit mới>` ở bước tiếp theo (thay chỗ `<hash commit mới>` bằng đúng commit vừa đưa lên Drive; file cấp phép `dev` `permit_dev_x1_seed2026.json` giữ nguyên). Hướng dẫn này cũng là mẫu để dùng lại cho bước chấm `test` sau này (khi đổi đường dẫn cấp phép/split).

> [!IMPORTANT]
> - Chọn **Runtime → Change runtime type → GPU L4** trước khi chạy.
> - **Thời gian dự kiến:** chép dữ liệu khoảng **10–15 phút**, chấm 38.777 mẫu khoảng **30–45 phút** (ước lượng **1–2 đơn vị Colab**).
> - **Không dùng `--limit`** (chạy đủ 38.777 mẫu `dev-full`).
> - **Không thử phiên bản thư viện khác**; phải gỡ `torchvision` cài sẵn ở Ô 3a để tránh xung đột với `torch==2.11.0` khi nạp `Wav2Vec2Model`; nếu gặp lỗi khác thì dừng và chụp màn hình gửi Claude.
> - **TF32 trên CUDA:** từ **PREGATE-02-FIX2**, evaluator tự tắt TF32 (`cuda_matmul_allow_tf32=false`, `cudnn_allow_tf32=false`) trước khi nạp mô hình với `--device cuda` và ghi khối `"tf32"` vào file kết quả.
> - **Không chạy lại Ô 5** nếu trên `/content/out/` hoặc Drive đã có kết quả hoàn tất (nếu chạy lại cùng cấp phép khi đã có kết quả hoàn chỉnh, script sẽ tự bỏ qua).
> - Kỳ vọng `permit_sha256`: `f9efd2076d824d4250c287485d7376beed0a19fff36f6f3ea316b29495f2a027`; `dev_eer` tham chiếu trong registry: `0.008162105092178998` (`0.816211%`).

---

## Ô 1 — Gắn Google Drive và kiểm tra GPU L4

```python
from google.colab import drive
import torch

drive.mount('/content/drive')
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
assert torch.cuda.is_available(), "CUDA không khả dụng — dừng, chụp màn hình gửi Claude!"
assert "L4" in torch.cuda.get_device_name(0), f"Không phải GPU L4: {torch.cuda.get_device_name(0)}"
```

---

## Ô 2 — Chép source snapshot `<hash commit mới>` vào ổ cục bộ và kiểm `registry_relpath` / `disable_tf32`

```python
!rm -rf /content/src_tree && cp -r /content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-24/source_<hash commit mới> /content/src_tree
%cd /content/src_tree
!ls -la scripts/evaluate_full_split.py configs/test_evaluation.json reports/model_registry_v1.json colab/xlsr_colab_entry.py
!grep -n "def registry_relpath\|def disable_tf32" scripts/evaluate_full_split.py
src_code = open("scripts/evaluate_full_split.py", encoding="utf-8").read()
assert "def registry_relpath(" in src_code, "Thiếu registry_relpath trong evaluate_full_split.py!"
assert "def disable_tf32(" in src_code, "Thiếu disable_tf32 trong evaluate_full_split.py!"
```

---

## Ô 3 — Cài đúng phiên bản thư viện đã khóa

**Ô 3a — Cài đặt phiên bản thư viện và gỡ `torchvision`** (Colab cài sẵn `torchvision` biên dịch cho `torch` mới hơn nên gây lỗi `operator torchvision::nms does not exist` khi nạp `Wav2Vec2Model` sau khi hạ `torch==2.11.0`; mô hình âm thanh không dùng `torchvision`):

```python
import torch
print("Before:", torch.__version__, torch.version.cuda)
if torch.__version__ != "2.11.0+cu130":
    !pip install torch==2.11.0 torchaudio==2.11.0
!pip install --no-deps transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2 numpy==2.1.3
!pip uninstall -y torchvision
```

Sau khi Ô 3a chạy xong, **bắt buộc chọn Runtime → Restart session**, sau đó chạy lại **Ô 1** rồi chạy **Ô 3b** bên dưới:

**Ô 3b — Kiểm tra phiên bản sau Restart session:**

```python
%cd /content/src_tree
import torch, numpy, transformers
from transformers import Wav2Vec2Model
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| numpy:", numpy.__version__, "| transformers:", transformers.__version__, "| gpu:", torch.cuda.get_device_name(0), "| Wav2Vec2Model OK")
assert torch.cuda.is_available(), "CUDA không khả dụng sau Restart — dừng, chụp màn hình gửi Claude!"
assert torch.__version__ == "2.11.0+cu130", f"Sai torch: {torch.__version__}"
assert torch.version.cuda == "13.0", f"Sai CUDA: {torch.version.cuda}"
assert numpy.__version__ == "2.1.3", f"Sai numpy: {numpy.__version__}"
assert transformers.__version__ == "4.57.6", f"Sai transformers: {transformers.__version__}"
```

---

## Ô 4 — Chép dữ liệu `dev-full`, trọng số XLS-R 300M và checkpoint vào ổ cục bộ

```python
!mkdir -p /content/data /content/ckpt /content/out
!cp /content/drive/MyDrive/DoAnTTNT_backup/data/manifests/closed_dev_full_v1.csv /content/data/
!rm -rf /content/data/closed_dev_full_v1 && cp -r /content/drive/MyDrive/DoAnTTNT_backup/data/processed/packed/closed_dev_full_v1 /content/data/
!rm -rf /content/data/wav2vec2-xls-r-300m && cp -r /content/drive/MyDrive/DoAnTTNT_backup/data/raw/xlsr/wav2vec2-xls-r-300m /content/data/
!mkdir -p /content/ckpt/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f
!cp /content/drive/MyDrive/DoAnTTNT_backup/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f/checkpoint.pt /content/ckpt/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f/checkpoint.pt
!ls -lh /content/data/closed_dev_full_v1.csv /content/data/closed_dev_full_v1/waveforms.f32 /content/ckpt/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f/checkpoint.pt /content/drive/MyDrive/DoAnTTNT_backup/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/reports/xlsr_X1-L8-lr3e-5_seed2026.json /content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-24/pregate02/permit_dev_x1_seed2026.json
```

---

## Ô 5 — Chạy chấm `dev-full` bằng cấp phép (38.777 mẫu)

```bash
%%bash
set -o pipefail
cd /content/src_tree
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/pregate02_x1_seed2026"
if [ -d "$DRIVE_OUT" ] && [ -n "$(ls -A "$DRIVE_OUT")" ]; then
  echo "DUNG: Thu muc ket qua tren Drive da co file: $DRIVE_OUT" >&2
  exit 1
fi
mkdir -p /content/out
python scripts/evaluate_full_split.py \
  --permit /content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-24/pregate02/permit_dev_x1_seed2026.json \
  --config /content/src_tree/configs/test_evaluation.json \
  --registry /content/src_tree/reports/model_registry_v1.json \
  --data-root /content/data \
  --checkpoint-root /content/ckpt \
  --weights-dir /content/data/wav2vec2-xls-r-300m \
  --reference-root /content/drive/MyDrive/DoAnTTNT_backup \
  --device cuda \
  --output-dir /content/out 2>&1 | tee /content/out/run.log
EXIT_CODE=${PIPESTATUS[0]}
echo "EXIT_CODE=$EXIT_CODE"
exit "$EXIT_CODE"
```

---

## Ô 6 — Tự kiểm kết quả và khối `reproduction`

```python
import json
from pathlib import Path

out_path = Path("/content/out/dev__X1-L8-lr3e-5-seed2026__original.json")
assert out_path.is_file(), f"Thiếu file kết quả: {out_path}"
data = json.loads(out_path.read_text(encoding="utf-8"))
assert data.get("complete") is True, f"complete != True: {data.get('complete')}"
assert data.get("samples") == 38777, f"samples != 38777: {data.get('samples')}"
assert "reproduction" in data, "Thiếu khối reproduction — kiểm tra --reference-root và source_report trên Drive!"
assert data["reproduction"].get("passed") is True, f"Tái tạo không đạt: {data['reproduction']}"
assert "tf32" in data, "Thiếu khối tf32 trong kết quả!"
assert data["tf32"].get("cuda_matmul_allow_tf32") is False and data["tf32"].get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {data['tf32']}"

print("model_id:", data.get("model_id"))
print("samples:", data.get("samples"))
print("tf32:", data["tf32"])
print("eer:", data.get("metrics", {}).get("eer"), "(registry:", 0.008162105092178998, ")")
print("permit_sha256:", data.get("permit_sha256"))
print("reproduction:", json.dumps(data["reproduction"], ensure_ascii=False, indent=2))
```

---

## Ô 7 — Lưu kết quả, `pip freeze` và `nvidia-smi` lên Drive

```python
!mkdir -p /content/drive/MyDrive/DoAnTTNT_colab_outputs/pregate02_x1_seed2026
!pip freeze > /content/out/pip_freeze.txt
!nvidia-smi > /content/out/nvidia_smi.txt
!cp -v /content/out/* /content/drive/MyDrive/DoAnTTNT_colab_outputs/pregate02_x1_seed2026/
!ls -lh /content/drive/MyDrive/DoAnTTNT_colab_outputs/pregate02_x1_seed2026/
```

Sau khi Ô 7 chạy xong, tải toàn bộ file trong `DoAnTTNT_colab_outputs/pregate02_x1_seed2026` về máy để Claude kiểm độc lập trước khi mở cổng `test`.
