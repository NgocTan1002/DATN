# Hướng dẫn chấm test B0-v2 trên CPU cục bộ (GATE-01, D037)

Tài liệu này dành cho người dùng **tự chạy trong cửa sổ PowerShell riêng** trên máy cục bộ (job dài; không chạy bằng tác vụ nền của agent). Tổng cộng gồm **6 mô hình B0-v2** (**15 lượt mô hình × điều kiện** trên `30.698` mẫu `test-full`).

> [!IMPORTANT]
> - **Không để máy ngủ (Sleep / Hibernate):** cắm nguồn điện và tắt chế độ tự ngủ trong PowerShell/Windows Settings trước khi chạy.
> - **Thời gian dự kiến:** theo `reports/pre_test_inventory.md` (PREP-01), riêng 3 seed B0 ×1 × 4 điều kiện (12 lượt) dự kiến **4,62 giờ cơ sở / 5,78 giờ (+25%)** (khoảng **6 giờ**); cộng thêm `scale2-B0-v2` 3 seed × `original` (3 lượt, ước ~1,14–1,42 giờ), tổng hai đợt khoảng **6–7,5 giờ**.
> - **Cấm xóa khóa:** tuyệt đối không xóa thư mục `.cache/test_once*` hoặc file trong `reports/test_permits/`.

## Hai file cấp phép B0-v2

| Cấp phép | Quyết định | Config | Registry | Mô hình × điều kiện | `permit_sha256` |
|---|---|---|---|---:|---|
| `reports/test_permits/permit_test_v1_b0.json` | `D032` | `configs/test_evaluation.json` | `reports/model_registry_v1.json` | 3 × 4 = 12 lượt | `487886e4bc9d1a3d0d56c84454ff39ca158aa45d72c29db11e1a4d8ea4984487` |
| `reports/test_permits/permit_test_scale2_b0.json` | `D036` | `configs/test_evaluation_scale2.json` | `reports/model_registry_scale2.json` | 3 × 1 = 3 lượt | `a151aba172d27f31806edbe95a3ebc9e39665e136698b6525a41f8534ba053b9` |

---

## Bước 1 — Chuẩn bị `data_root_test` (chỉ làm một lần)

Mở PowerShell tại `C:\Users\Admin\Documents\DoAnTTNT` và chạy các lệnh sau để tạo thư mục `data_root_test` gồm bản sao `closed_test_full_v1.csv` và junction trỏ tới thư mục packed `closed_test_full_v1` (không nhân đôi 12 GB dữ liệu):

```powershell
Set-Location C:\Users\Admin\Documents\DoAnTTNT
New-Item -ItemType Directory -Force -Path C:\Users\Admin\Documents\DoAnTTNT\.cache\gate01\data_root_test
Copy-Item C:\Users\Admin\Documents\DoAnTTNT\data\manifests\closed_test_full_v1.csv C:\Users\Admin\Documents\DoAnTTNT\.cache\gate01\data_root_test\closed_test_full_v1.csv -Force
New-Item -ItemType Junction -Path C:\Users\Admin\Documents\DoAnTTNT\.cache\gate01\data_root_test\closed_test_full_v1 -Target C:\Users\Admin\Documents\DoAnTTNT\data\processed\packed\closed_test_full_v1
Get-ChildItem C:\Users\Admin\Documents\DoAnTTNT\.cache\gate01\data_root_test
```

---

## Bước 2 — Chạy chấm nhóm B0-v2 ×1 (D032, 12 lượt)

```powershell
Set-Location C:\Users\Admin\Documents\DoAnTTNT
New-Item -ItemType Directory -Force -Path C:\Users\Admin\Documents\DoAnTTNT\reports\test_scoring\permit_test_v1_b0 | Out-Null
$env:PYTHONUTF8 = 1
C:\Users\Admin\Documents\DoAnTTNT\.venv\Scripts\python.exe scripts\evaluate_full_split.py `
  --permit C:\Users\Admin\Documents\DoAnTTNT\reports\test_permits\permit_test_v1_b0.json `
  --config C:\Users\Admin\Documents\DoAnTTNT\configs\test_evaluation.json `
  --registry C:\Users\Admin\Documents\DoAnTTNT\reports\model_registry_v1.json `
  --data-root C:\Users\Admin\Documents\DoAnTTNT\.cache\gate01\data_root_test `
  --checkpoint-root C:\Users\Admin\Documents\DoAnTTNT `
  --device cpu `
  --output-dir C:\Users\Admin\Documents\DoAnTTNT\reports\test_scoring\permit_test_v1_b0 2>&1 | Tee-Object -FilePath C:\Users\Admin\Documents\DoAnTTNT\reports\test_scoring\permit_test_v1_b0\run.log -Append
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

---

## Bước 3 — Chạy chấm nhóm B0-v2 ×2 / scale2 (D036, 3 lượt)

```powershell
Set-Location C:\Users\Admin\Documents\DoAnTTNT
New-Item -ItemType Directory -Force -Path C:\Users\Admin\Documents\DoAnTTNT\reports\test_scoring\permit_test_scale2_b0 | Out-Null
$env:PYTHONUTF8 = 1
C:\Users\Admin\Documents\DoAnTTNT\.venv\Scripts\python.exe scripts\evaluate_full_split.py `
  --permit C:\Users\Admin\Documents\DoAnTTNT\reports\test_permits\permit_test_scale2_b0.json `
  --config C:\Users\Admin\Documents\DoAnTTNT\configs\test_evaluation_scale2.json `
  --registry C:\Users\Admin\Documents\DoAnTTNT\reports\model_registry_scale2.json `
  --data-root C:\Users\Admin\Documents\DoAnTTNT\.cache\gate01\data_root_test `
  --checkpoint-root C:\Users\Admin\Documents\DoAnTTNT `
  --device cpu `
  --output-dir C:\Users\Admin\Documents\DoAnTTNT\reports\test_scoring\permit_test_scale2_b0 2>&1 | Tee-Object -FilePath C:\Users\Admin\Documents\DoAnTTNT\reports\test_scoring\permit_test_scale2_b0\run.log -Append
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

---

## Theo dõi tiến độ và kiểm tra sau khi xong

Mở một cửa sổ PowerShell thứ hai để theo dõi log hoặc đếm số lượt hoàn thành mà không làm gián đoạn quá trình chạy:

```powershell
# Xem 20 dòng log mới nhất của đợt v1
Get-Content C:\Users\Admin\Documents\DoAnTTNT\reports\test_scoring\permit_test_v1_b0\run.log -Tail 20 -Wait
```

Sau khi cả hai đợt kết thúc (`EXIT_CODE=0`), chạy kiểm tra hoàn tất 15 file kết quả (`12 + 3` lượt):

```powershell
$env:PYTHONUTF8 = 1
C:\Users\Admin\Documents\DoAnTTNT\.venv\Scripts\python.exe -c "import json, pathlib; checks=[('reports/test_scoring/permit_test_v1_b0', '487886e4bc9d1a3d0d56c84454ff39ca158aa45d72c29db11e1a4d8ea4984487', 12), ('reports/test_scoring/permit_test_scale2_b0', 'a151aba172d27f31806edbe95a3ebc9e39665e136698b6525a41f8534ba053b9', 3)]; [print(d, 'files=', len(fs:=sorted(pathlib.Path(d).glob('test__*.json'))), 'ok=', all((j:=json.loads(f.read_text('utf-8')))['complete'] is True and j['samples']==30698 and j['permit_sha256']==ps for f in fs)) for d, ps, n in checks]"
```

---

## Quy tắc chạy tiếp khi máy tắt giữa chừng (D037 mục 5)

- Mỗi lượt `(mô hình, điều kiện)` sau khi chấm xong sẽ ghi `"complete": true` vào file `test__<model_id>__<điều kiện>.json`. Lượt đã `complete: true` là **cuối cùng**, không bao giờ chấm lại.
- Nếu máy tắt, mất điện hoặc phiên PowerShell bị đóng giữa chừng: mở lại PowerShell, ghi chú ngắn lý do vào `run.log` (ví dụ `Add-Content ... "RESUME after unexpected shutdown"`), rồi **chạy lại đúng nguyên văn lệnh Bước 2 (hoặc Bước 3)**. Evaluator sẽ tự động kiểm tra và bỏ qua mọi lượt đã có `"complete": true`, chỉ chạy tiếp các lượt còn dở hoặc chưa bắt đầu.
- **Không xóa** bất kỳ file `test__*.json` nào trong `reports\test_scoring\`, kể cả file đang ghi dở (`complete: false` sẽ tự được ghi đè sạch khi chạy tiếp cùng cấp phép).
