# Kiểm tra tương đương suy luận demo (DEMO-01 Parity)

- **Thời điểm (UTC):** 2026-12-03T08:07:22.583203+00:00
- **Split:** `closed_dev` (`data/processed/packed/closed_dev_full_v1`)
- **Model ID:** `scale2-X1-L8-lr3e-5-seed2027` (family `X1-scale2`)
- **Registry:** `reports/model_registry_scale2.json`
- **Source report:** `kaggle_outputs/xlsr-d036-scale2-s3-seed2027-v1/reports/xlsr_scale2_X1-L8-lr3e-5_seed2027.json`
- **Checkpoint SHA-256:** `a9ed12b3cdb3805f46836cb2a371e07014fdab835704eacf6956edecb31c4e6f`
- **Dev EER:** `0.002396` (0.2396%)
- **Decision threshold (closed_dev):** `0.0578256079418`
- **Kết quả D034:** **ĐẠT** (8/8 mẫu)
- **Max |Δlogit|:** `6.886826e-02`
- **Max float32 gap logit:** `1.823216e-01`
- **Max excess over tolerance:** `-4.999626e-02`
- **Số đổi quyết định / ngoài biên 0,05:** `0` / `0`

## Chi tiết 8 mẫu closed_dev (≤ 64.000 mẫu)

| Index | File | Nhãn | Loại | Số mẫu | Score lưu | Logit lưu | Score demo | Logit demo | |Δlogit| | Gap f32 | Kết luận |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `id00015/00000.wav` | 0 | bonafide | 32640 | 5.169533e-11 | -23.685654 | 5.169513e-11 | -23.685658 | 3.806362e-06 | 6.711336e-08 | Thật |
| 1 | `id00015/00001.wav` | 0 | bonafide | 58240 | 6.197289e-11 | -23.504324 | 6.197278e-11 | -23.504326 | 1.816007e-06 | 1.119666e-07 | Thật |
| 2 | `id00015/00002.wav` | 0 | bonafide | 58240 | 5.422193e-11 | -23.637936 | 5.422183e-11 | -23.637938 | 1.915158e-06 | 6.398605e-08 | Thật |
| 3 | `id00015/00003.wav` | 0 | bonafide | 39040 | 6.474901e-11 | -23.460503 | 6.474914e-11 | -23.460501 | 1.961437e-06 | 1.071660e-07 | Thật |
| 7319 | `id00532/adversarial_attack/54569.wav` | 1 | adversarial_attack | 57920 | 9.999996e-01 | 14.843773 | 9.999996e-01 | 14.774904 | 6.886826e-02 | 1.823216e-01 | Giả mạo |
| 7321 | `id00532/adversarial_attack/54571.wav` | 1 | adversarial_attack | 57920 | 9.999996e-01 | 14.843773 | 9.999996e-01 | 14.818328 | 2.544460e-02 | 1.823216e-01 | Giả mạo |
| 7322 | `id00532/adversarial_attack/54572.wav` | 1 | adversarial_attack | 57920 | 9.999996e-01 | 14.843773 | 9.999996e-01 | 14.849772 | 5.999947e-03 | 1.823216e-01 | Giả mạo |
| 7349 | `id00532/adversarial_attack/54599.wav` | 1 | adversarial_attack | 51520 | 9.999993e-01 | 14.150625 | 9.999993e-01 | 14.097516 | 5.310891e-02 | 8.701144e-02 | Giả mạo |
