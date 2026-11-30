# Hướng dẫn chấm test XLS-R trên Google Colab T4 (GATE-01, D037)

Tài liệu này dùng để chấm **12 mô hình XLS-R** (**21 lượt mô hình × điều kiện**) trên tập `test-full` (**30.698 mẫu / 162 shard**) bằng GPU **NVIDIA Tesla T4** trên Google Colab theo ghi chú D037 ngày 30/11/2026.

> [!IMPORTANT]
> - **Runtime bắt buộc:** `Runtime → Change runtime type → T4 GPU` (không dùng L4, không trộn Kaggle; mọi mô hình XLS-R phải chấm trên cùng Colab T4).
> - **Snapshot mã nguồn:** `/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-24/source_54bb607` (evaluator giống hệt `HEAD`; đường `--permit` không đòi `test_gate_open=true` trong config của snapshot).
> - **Thư mục cấp phép trên Drive:** `/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/`.
> - **Không dùng `--limit`**, không đổi phiên bản thư viện, không chỉnh sửa file cấp phép hoặc file kết quả.
> - **Ước tính thời gian:** số đo Colab T4 trên `dev-full` là `2.698 giây / 38.777 mẫu` ⇒ `test-full` (`30.698` mẫu) khoảng **2136 giây ≈ 35.6 phút/lượt** (chưa gồm thời gian lọc CPU ở `roundtrip_40k`, `lowpass_7k`, `lowpass_4k` và ~10–15 phút chép dữ liệu đầu phiên).

## Ba file cấp phép XLS-R và mã kiểm tra

| Tên cấp phép | Quyết định | Config trong `src_tree` | Registry trong `src_tree` | Số mô hình | Số lượt | `permit_sha256` |
|---|---|---|---|---:|---:|---|
| `permit_test_v1_xlsr.json` | `D032` | `configs/test_evaluation.json` | `reports/model_registry_v1.json` | 6 | 15 | `26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb` |
| `permit_test_x1r.json` | `D035` | `configs/test_evaluation_x1r.json` | `reports/model_registry_x1r.json` | 3 | 3 | `f953d0609db1398d4b55692178d27d3ac4cde6183066c0d82e6b4465dd9986c9` |
| `permit_test_scale2_xlsr.json` | `D036` | `configs/test_evaluation_scale2.json` | `reports/model_registry_scale2.json` | 3 | 3 | `5196e0a5c6f48b41d7bbbef75aa8bcc68db5619eb5a888d39a3aa06c0183bf6c` |

## Kế hoạch 5 phiên chạy (12 mô hình / 21 lượt)

| Phiên | Cấp phép | Các mô hình trong phiên | Số lượt | Thời gian ước tính |
|---|---|---|---:|---|
| Phiên 1 | `permit_test_v1_xlsr.json` | `X1-L8-lr3e-5-seed2026`, `X0-seed2026` | 4 + 1 = 5 lượt | ~3,3–3,8 giờ |
| Phiên 2 | `permit_test_v1_xlsr.json` | `X1-L8-lr3e-5-seed2027`, `X0-seed2027` | 4 + 1 = 5 lượt | ~3,3–3,8 giờ |
| Phiên 3 | `permit_test_v1_xlsr.json` | `X1-L8-lr3e-5-seed2028`, `X0-seed2028` | 4 + 1 = 5 lượt | ~3,3–3,8 giờ |
| Phiên 4 | `permit_test_x1r.json` | `X1-L8-lr3e-5-lp7k-seed2026`, `X1-L8-lr3e-5-lp7k-seed2027`, `X1-L8-lr3e-5-lp7k-seed2028` | 3 lượt | ~2,0–2,5 giờ |
| Phiên 5 | `permit_test_scale2_xlsr.json` | `scale2-X1-L8-lr3e-5-seed2026`, `scale2-X1-L8-lr3e-5-seed2027`, `scale2-X1-L8-lr3e-5-seed2028` | 3 lượt | ~1,8–2,2 giờ |

---

## Các ô chung (chạy ở đầu mỗi phiên Colab)

### Ô 1 — Gắn Drive và kiểm tra GPU T4

```python
from google.colab import drive
import torch

drive.mount('/content/drive')
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
assert torch.cuda.is_available(), "CUDA không khả dụng — dừng ngay!"
gpu_name = torch.cuda.get_device_name(0)
print("GPU:", gpu_name)
assert "T4" in gpu_name, f"Không phải GPU T4: {gpu_name}"
```

### Ô 2 — Chép `source_54bb607` vào `/content/src_tree`

```python
!rm -rf /content/src_tree && cp -r /content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-24/source_54bb607 /content/src_tree
%cd /content/src_tree
!ls -la scripts/evaluate_full_split.py configs/test_evaluation.json configs/test_evaluation_x1r.json configs/test_evaluation_scale2.json reports/model_registry_v1.json reports/model_registry_x1r.json reports/model_registry_scale2.json colab/xlsr_colab_entry.py
src_code = open("scripts/evaluate_full_split.py", encoding="utf-8").read()
assert "def registry_relpath(" in src_code and "def disable_tf32(" in src_code
```

### Ô 3a — Cài đặt phiên bản thư viện đã khóa và gỡ `torchvision`

```python
import torch
print("Before:", torch.__version__, torch.version.cuda)
if torch.__version__ != "2.11.0+cu130":
    !pip install torch==2.11.0 torchaudio==2.11.0
!pip install --no-deps transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2 numpy==2.1.3
!pip uninstall -y torchvision
```

Sau khi Ô 3a xong, **bắt buộc chọn `Runtime → Restart session`**, sau đó chạy lại **Ô 1**, rồi chạy **Ô 3b**.

### Ô 3b — Kiểm tra phiên bản sau Restart session

```python
%cd /content/src_tree
import torch, numpy, transformers
from transformers import Wav2Vec2Model
gpu_name = torch.cuda.get_device_name(0)
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| numpy:", numpy.__version__, "| transformers:", transformers.__version__, "| gpu:", gpu_name, "| Wav2Vec2Model OK")
assert torch.cuda.is_available() and "T4" in gpu_name
assert torch.__version__ == "2.11.0+cu130"
assert torch.version.cuda == "13.0"
assert numpy.__version__ == "2.1.3"
assert transformers.__version__ == "4.57.6"
```

### Ô 4 — Chép `closed_test_full_v1` và trọng số `wav2vec2-xls-r-300m` vào `/content/data/`

```python
!mkdir -p /content/data /content/ckpt /content/out
!cp /content/drive/MyDrive/DoAnTTNT_backup/data/manifests/closed_test_full_v1.csv /content/data/
!rm -rf /content/data/closed_test_full_v1 && cp -r /content/drive/MyDrive/DoAnTTNT_backup/data/processed/packed/closed_test_full_v1 /content/data/
!rm -rf /content/data/wav2vec2-xls-r-300m && cp -r /content/drive/MyDrive/DoAnTTNT_backup/data/raw/xlsr/wav2vec2-xls-r-300m /content/data/
!ls -lh /content/data/closed_test_full_v1.csv /content/data/closed_test_full_v1/waveforms.f32 /content/data/wav2vec2-xls-r-300m/pytorch_model.bin
```

### Ô đồng bộ đầu phiên — Khôi phục kết quả đã có trên Drive (bắt buộc nếu phiên trước đã chạy dở hoặc chạy tiếp cùng cấp phép)

Đổi `PERMIT_STEM` tương ứng với cấp phép của phiên (`permit_test_v1_xlsr`, `permit_test_x1r`, hoặc `permit_test_scale2_xlsr`):

```python
from pathlib import Path
import shutil

PERMIT_STEM = "permit_test_v1_xlsr"  # đổi thành permit_test_x1r hoặc permit_test_scale2_xlsr tùy phiên
drive_out = Path(f"/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/{PERMIT_STEM}")
local_out = Path(f"/content/out/{PERMIT_STEM}")
local_out.mkdir(parents=True, exist_ok=True)
drive_out.mkdir(parents=True, exist_ok=True)
copied = []
for src in sorted(drive_out.glob('*')):
    if src.is_file():
        shutil.copy2(src, local_out / src.name)
        copied.append(src.name)
print(f"Đã đồng bộ {len(copied)} file từ {drive_out} -> {local_out}:", copied)
```

---

## Các ô chấm từng mô hình (chấm đúng một mô hình mỗi lần)

Mỗi mô hình gồm: (A) chép checkpoint tương đối vào `/content/ckpt/`, chạy `evaluate_full_split.py --models <model_id>` và sao lưu ngay kết quả lên Drive; (B) ô kiểm kết quả JSON sau khi chạy xong.

### Phiên 1 (`permit_test_v1_xlsr.json` — ~3,3–3,8 giờ)

#### Mô hình `X1-L8-lr3e-5-seed2026` (`X1`, điều kiện: `original, roundtrip_40k, lowpass_7k, lowpass_4k`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_v1_xlsr"
MODEL_ID="X1-L8-lr3e-5-seed2026"
CKPT_REL="kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2026/checkpoints/xlsr_X1-L8-lr3e-5_seed2026/g-eb35f3c2379f4a47bd22744c9be1dd8f" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original roundtrip_40k lowpass_7k lowpass_4k; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation.json \
    --registry /content/src_tree/reports/model_registry_v1.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_v1_xlsr")
expected_permit_sha = "26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb"
for cond in ["original", "roundtrip_40k", "lowpass_7k", "lowpass_4k"]:
    p = out_dir / f"test__X1-L8-lr3e-5-seed2026__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

#### Mô hình `X0-seed2026` (`X0`, điều kiện: `original`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_v1_xlsr"
MODEL_ID="X0-seed2026"
CKPT_REL="kaggle_outputs/xlsr-d028-x0-seed2026-s1/checkpoints/xlsr_X0_seed2026/g-abed3ebec5414723ba47db431882f748/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-x0-seed2026-s1/checkpoints/xlsr_X0_seed2026/g-abed3ebec5414723ba47db431882f748" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation.json \
    --registry /content/src_tree/reports/model_registry_v1.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_v1_xlsr")
expected_permit_sha = "26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb"
for cond in ["original"]:
    p = out_dir / f"test__X0-seed2026__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

### Phiên 2 (`permit_test_v1_xlsr.json` — ~3,3–3,8 giờ)

#### Mô hình `X1-L8-lr3e-5-seed2027` (`X1`, điều kiện: `original, roundtrip_40k, lowpass_7k, lowpass_4k`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_v1_xlsr"
MODEL_ID="X1-L8-lr3e-5-seed2027"
CKPT_REL="kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2027-resume1/checkpoints/xlsr_X1-L8-lr3e-5_seed2027/g-282249872e1b414a9d94f0b1803cdff3/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2027-resume1/checkpoints/xlsr_X1-L8-lr3e-5_seed2027/g-282249872e1b414a9d94f0b1803cdff3" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original roundtrip_40k lowpass_7k lowpass_4k; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation.json \
    --registry /content/src_tree/reports/model_registry_v1.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_v1_xlsr")
expected_permit_sha = "26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb"
for cond in ["original", "roundtrip_40k", "lowpass_7k", "lowpass_4k"]:
    p = out_dir / f"test__X1-L8-lr3e-5-seed2027__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

#### Mô hình `X0-seed2027` (`X0`, điều kiện: `original`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_v1_xlsr"
MODEL_ID="X0-seed2027"
CKPT_REL="kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2027/g-b5f83eeebb6e495687bbfc18582ccb2e/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2027/g-b5f83eeebb6e495687bbfc18582ccb2e" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation.json \
    --registry /content/src_tree/reports/model_registry_v1.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_v1_xlsr")
expected_permit_sha = "26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb"
for cond in ["original"]:
    p = out_dir / f"test__X0-seed2027__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

### Phiên 3 (`permit_test_v1_xlsr.json` — ~3,3–3,8 giờ)

#### Mô hình `X1-L8-lr3e-5-seed2028` (`X1`, điều kiện: `original, roundtrip_40k, lowpass_7k, lowpass_4k`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_v1_xlsr"
MODEL_ID="X1-L8-lr3e-5-seed2028"
CKPT_REL="kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2028/checkpoints/xlsr_X1-L8-lr3e-5_seed2028/g-f2b46a53c64546cda26fb9156cabc0bf/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X1-L8-lr3e-5-seed2028/checkpoints/xlsr_X1-L8-lr3e-5_seed2028/g-f2b46a53c64546cda26fb9156cabc0bf" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original roundtrip_40k lowpass_7k lowpass_4k; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation.json \
    --registry /content/src_tree/reports/model_registry_v1.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_v1_xlsr")
expected_permit_sha = "26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb"
for cond in ["original", "roundtrip_40k", "lowpass_7k", "lowpass_4k"]:
    p = out_dir / f"test__X1-L8-lr3e-5-seed2028__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

#### Mô hình `X0-seed2028` (`X0`, điều kiện: `original`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_v1_xlsr"
MODEL_ID="X0-seed2028"
CKPT_REL="kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2028/g-566455e72f93402e85f17b3c3dfe935e/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X0-pair-seed2027-2028-v1/checkpoints/xlsr_X0_seed2028/g-566455e72f93402e85f17b3c3dfe935e" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation.json \
    --registry /content/src_tree/reports/model_registry_v1.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_v1_xlsr")
expected_permit_sha = "26c801a32ee93f9b05d949ea67aa40b5c998a588c871b125648ed7dda98fe0bb"
for cond in ["original"]:
    p = out_dir / f"test__X0-seed2028__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

### Phiên 4 (`permit_test_x1r.json` — ~2,0–2,5 giờ)

#### Mô hình `X1-L8-lr3e-5-lp7k-seed2026` (`X1R`, điều kiện: `lowpass_7k`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_x1r"
MODEL_ID="X1-L8-lr3e-5-lp7k-seed2026"
CKPT_REL="kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2026/g-98c5c2e9fc9e4f3cad966e8c6147add8/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X1R-seed2026-resume1-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2026/g-98c5c2e9fc9e4f3cad966e8c6147add8" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in lowpass_7k; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation_x1r.json \
    --registry /content/src_tree/reports/model_registry_x1r.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_x1r")
expected_permit_sha = "f953d0609db1398d4b55692178d27d3ac4cde6183066c0d82e6b4465dd9986c9"
for cond in ["lowpass_7k"]:
    p = out_dir / f"test__X1-L8-lr3e-5-lp7k-seed2026__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

#### Mô hình `X1-L8-lr3e-5-lp7k-seed2027` (`X1R`, điều kiện: `lowpass_7k`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_x1r"
MODEL_ID="X1-L8-lr3e-5-lp7k-seed2027"
CKPT_REL="kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2027/g-a543c4754fcb45b487282d145e318f0a/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X1R-pair-seed2026-2027-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2027/g-a543c4754fcb45b487282d145e318f0a" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in lowpass_7k; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation_x1r.json \
    --registry /content/src_tree/reports/model_registry_x1r.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_x1r")
expected_permit_sha = "f953d0609db1398d4b55692178d27d3ac4cde6183066c0d82e6b4465dd9986c9"
for cond in ["lowpass_7k"]:
    p = out_dir / f"test__X1-L8-lr3e-5-lp7k-seed2027__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

#### Mô hình `X1-L8-lr3e-5-lp7k-seed2028` (`X1R`, điều kiện: `lowpass_7k`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_x1r"
MODEL_ID="X1-L8-lr3e-5-lp7k-seed2028"
CKPT_REL="kaggle_outputs/xlsr-d028-X1R-seed2028-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2028/g-cf5a69e95e384ee6b3352668aa948e70/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d028-X1R-seed2028-v1/checkpoints/xlsr_X1-L8-lr3e-5-lp7k_seed2028/g-cf5a69e95e384ee6b3352668aa948e70" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in lowpass_7k; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation_x1r.json \
    --registry /content/src_tree/reports/model_registry_x1r.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_x1r")
expected_permit_sha = "f953d0609db1398d4b55692178d27d3ac4cde6183066c0d82e6b4465dd9986c9"
for cond in ["lowpass_7k"]:
    p = out_dir / f"test__X1-L8-lr3e-5-lp7k-seed2028__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

### Phiên 5 (`permit_test_scale2_xlsr.json` — ~1,8–2,2 giờ)

#### Mô hình `scale2-X1-L8-lr3e-5-seed2026` (`X1-scale2`, điều kiện: `original`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_scale2_xlsr"
MODEL_ID="scale2-X1-L8-lr3e-5-seed2026"
CKPT_REL="kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2026/g-77f65dc59bdd4c87b939552eada88692/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2026/g-77f65dc59bdd4c87b939552eada88692" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation_scale2.json \
    --registry /content/src_tree/reports/model_registry_scale2.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_scale2_xlsr")
expected_permit_sha = "5196e0a5c6f48b41d7bbbef75aa8bcc68db5619eb5a888d39a3aa06c0183bf6c"
for cond in ["original"]:
    p = out_dir / f"test__scale2-X1-L8-lr3e-5-seed2026__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

#### Mô hình `scale2-X1-L8-lr3e-5-seed2027` (`X1-scale2`, điều kiện: `original`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_scale2_xlsr"
MODEL_ID="scale2-X1-L8-lr3e-5-seed2027"
CKPT_REL="kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2027/g-2f64908aa31b4ea09320fa58bfec0277/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2027/g-2f64908aa31b4ea09320fa58bfec0277" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation_scale2.json \
    --registry /content/src_tree/reports/model_registry_scale2.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_scale2_xlsr")
expected_permit_sha = "5196e0a5c6f48b41d7bbbef75aa8bcc68db5619eb5a888d39a3aa06c0183bf6c"
for cond in ["original"]:
    p = out_dir / f"test__scale2-X1-L8-lr3e-5-seed2027__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

#### Mô hình `scale2-X1-L8-lr3e-5-seed2028` (`X1-scale2`, điều kiện: `original`)

**Chấm và sao lưu lên Drive:**

```bash
%%bash
set -euo pipefail
cd /content/src_tree
PERMIT_STEM="permit_test_scale2_xlsr"
MODEL_ID="scale2-X1-L8-lr3e-5-seed2028"
CKPT_REL="kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2028/g-f38317599c1b49aa8a10acbab9723572/checkpoint.pt"
OUT_DIR="/content/out/${PERMIT_STEM}"
DRIVE_OUT="/content/drive/MyDrive/DoAnTTNT_colab_outputs/test_scoring/${PERMIT_STEM}"
mkdir -p "/content/ckpt/kaggle_outputs/xlsr-d036-scale2-pair-s2-v1/checkpoints/xlsr_scale2_X1-L8-lr3e-5_seed2028/g-f38317599c1b49aa8a10acbab9723572" "$OUT_DIR" "$DRIVE_OUT"
cp -f "/content/drive/MyDrive/DoAnTTNT_backup/${CKPT_REL}" "/content/ckpt/${CKPT_REL}"
# Chấm từng điều kiện một và chép lên Drive sau MỖI điều kiện (kể cả khi lỗi),
# để lượt đã complete không bao giờ chỉ nằm trên /content/out (D037 mục 5).
for COND in original; do
  set +e
  python scripts/evaluate_full_split.py \
    --permit "/content/drive/MyDrive/DoAnTTNT_backup/_local_only/2026-11-30/gate01/${PERMIT_STEM}.json" \
    --config /content/src_tree/configs/test_evaluation_scale2.json \
    --registry /content/src_tree/reports/model_registry_scale2.json \
    --data-root /content/data \
    --checkpoint-root /content/ckpt \
    --weights-dir /content/data/wav2vec2-xls-r-300m \
    --device cuda \
    --models "${MODEL_ID}" \
    --conditions "${COND}" \
    --output-dir "$OUT_DIR" 2>&1 | tee -a "${OUT_DIR}/run.log"
  CODE=${PIPESTATUS[0]}
  set -e
  pip freeze > "${OUT_DIR}/pip_freeze.txt"
  nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
  cp -v "${OUT_DIR}/"* "${DRIVE_OUT}/"
  if [ "$CODE" -ne 0 ]; then echo "EXIT_CODE=${CODE} (dừng ở điều kiện ${COND}; kết quả đã có đã được chép lên Drive)"; exit "$CODE"; fi
  echo "[XONG] ${MODEL_ID} | ${COND} | đã chép lên Drive"
done
echo "EXIT_CODE=0"
```

**Kiểm tra sau khi mô hình hoàn tất:**

```python
import json
from pathlib import Path

out_dir = Path("/content/out/permit_test_scale2_xlsr")
expected_permit_sha = "5196e0a5c6f48b41d7bbbef75aa8bcc68db5619eb5a888d39a3aa06c0183bf6c"
for cond in ["original"]:
    p = out_dir / f"test__scale2-X1-L8-lr3e-5-seed2028__{cond}.json"
    assert p.is_file(), f"Thiếu file kết quả: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("complete") is True, f"complete != True: {p}"
    assert d.get("samples") == 30698, f"samples != 30698: {p} -> {d.get('samples')}"
    assert d.get("permit_sha256") == expected_permit_sha, f"Sai permit_sha256: {p}"
    assert "T4" in (d.get("gpu_name") or ""), f"Sai gpu_name: {d.get('gpu_name')}"
    tf32 = d.get("tf32", {})
    assert tf32.get("cuda_matmul_allow_tf32") is False and tf32.get("cudnn_allow_tf32") is False, f"TF32 chưa tắt: {tf32}"
    print(f"[OK] {p.name} | samples={d['samples']} | eer={d['metrics']['eer']:.6f} | seconds={d['seconds']:.1f}")
```

---

## Quy tắc xử lý sự cố (D037 mục 5)

- Mỗi file `test__<model_id>__<điều kiện>.json` đã có `"complete": true` là **kết quả cuối cùng**, tuyệt đối không chấm lại.
- Nếu phiên Colab bị ngắt, hết đơn vị điện toán hoặc lỗi môi trường trước khi một lượt hoàn tất: mở phiên Colab T4 mới, chạy lại các ô chung (Ô 1–Ô 4), chạy **Ô đồng bộ đầu phiên** để kéo mọi kết quả đã xong từ Drive về `/content/out/<tên cấp phép>/`, rồi chạy lại **đúng lệnh với cùng file cấp phép**. Evaluator sẽ tự động bỏ qua mọi lượt đã `complete: true` và chỉ chạy phần còn thiếu. Ô chấm chạy từng điều kiện một và chép kết quả lên Drive sau mỗi điều kiện, kể cả khi lệnh lỗi, nên khi mất phiên chỉ mất lượt đang chạy dở (chưa ghi score, được chạy lại theo D037 mục 5).
- Ghi nhận rõ nguyên nhân sự cố vào cuối `/content/out/<tên cấp phép>/run.log` và sao lưu lại lên Drive.
- **Cấm:** xóa bất kỳ file kết quả `test__*.json` nào; tạo hay đổi sang cấp phép khác; hoặc tự ý chạy lại mô hình đã xong.
- Mọi trường hợp bất thường khác (lệch SHA, sai GPU, lỗi ngoài ngắt phiên): **dừng ngay và báo Claude** (D032 mục 7).
