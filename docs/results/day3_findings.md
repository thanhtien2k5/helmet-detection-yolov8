# Kết quả Ngày 3 — kiến trúc, E3b và chốt cấu hình cuối (E9)

Tập test chung: test v2, 75 ảnh / 88 box. Mốc so sánh: **E2 = 0.6004** (seed 42, cấu hình thắng sau ngày 2).
Nguồn: `results/experiments.csv`, `docs/eval/{e11,e3b,final_e2_s42,final_e2_s0,final_e2_s1}/`,
`docs/results/final_inference.{md,csv}`, backup `archive/backups/drive_backup_2026-12-20-day3{,v2}.zip`.
Toàn bộ chạy trên Colab T4 (2 tài khoản do hết quota; cùng gói code, cùng cấu hình).

## 1. Thí nghiệm seed 42

| ID | Thay đổi so với E2 | P | R | mAP50 | **mAP50-95** | helmet mAP50-95 | no helmet mAP50-95 | Δ so với E2 | phút T4 |
|---|---|---|---|---|---|---|---|---|---|
| E2 | — (v2c, 800, YOLOv8s) | 0.879 | 0.787 | 0.831 | **0.6004** | 0.547 | 0.654 | — | 23 |
| E11 | YOLOv8s → **YOLO11s** | 0.868 | 0.813 | 0.828 | **0.5818** | 0.541 | 0.622 | **−0.019** | 25 |
| E3b | aug của E3 + **150 epoch** | 0.830 | 0.812 | 0.813 | **0.5543** | 0.455 | 0.654 | **−0.046** | 38 |

Lỗi tại conf 0.25 (`src.modeling.analyze`):

| ID | TP / FP / FN | small TP / FP / FN | medium P / R | large P / R |
|---|---|---|---|---|
| E2 | 68 / 29 / 20 | 5 / 17 / 13 | 0.85 / 0.89 | 0.82 / 0.93 |
| E11 | **73** / 33 / **15** | 6 / 18 / 12 | 0.84 / **0.95** | 0.75 / 1.00 |
| E3b | **73** / 38 / **15** | 7 / 19 / 11 | 0.77 / 0.93 | 0.79 / 1.00 |

**Diễn giải**
- **E11 (YOLO11s)**: bắt thêm 5 box (FN 20 → 15, recall medium 0.89 → 0.95) nhưng thêm FP và box kém chặt hơn,
  nên mAP50 ngang E2 còn mAP50-95 thấp hơn 0.019. Không đổi kiến trúc.
- **E3b**: kéo dài lên 150 epoch làm E3 tệ hơn (0.5816 → 0.5543), không phải tốt hơn: helmet mAP50-95 giảm 0.483 → 0.455,
  FP tăng lên 38. Giả thuyết "E3 chỉ chưa hội tụ" bị bác bỏ; aug mạnh không hợp với tập nhỏ này.
- Cả hai đều chung kiểu với E3: **recall tăng, độ chặt của box giảm**. Nhóm small vẫn là điểm yếu chung (P/R ~0.25–0.39).
- **Quy tắc chọn**: không ứng viên nào hơn E2 > 0.01 → **WINNER = E2**.

## 2. E9 — E2 với 3 seed (đánh giá chuẩn, imgsz 800, không TTA)

| | seed 42 | seed 0 | seed 1 | **mean ± std** |
|---|---|---|---|---|
| E0 (v2a, 640) | 0.5734 | 0.5768 | 0.5607 | **0.5703 ± 0.0085** |
| **E2 (v2c, 800)** | 0.6004 | 0.5869 | 0.5691 | **0.5855 ± 0.0157** |

Theo lớp (mean 3 seed): helmet 0.544 → 0.546 (bằng), **no helmet 0.596 → 0.625 (+0.029)**.
P 0.833 → 0.837, R 0.823 → 0.788 (recall giảm).

**Diễn giải**
- Trung bình E2 hơn E0 **+0.015**, đạt ngưỡng 0.01 của tiêu chí thành công, nhưng **chưa chắc chắn thống kê**:
  với 3 seed, Welch t ≈ 1.5 (sai số chuẩn của hiệu 0.010). Seed 42 là seed may mắn nhất của E2 (0.6004 so với trung bình 0.5855).
- Độ lệch giữa các seed của E2 (0.016) lớn ngang các chênh lệch một seed ở ngày 2–3 (E3, E11 đều −0.019).
  → Các kết luận một seed chỉ là xu hướng; báo cáo cần ghi rõ.
- Seed 42 của E2 được train lại một lần trên Colab ngày 3 và cho đúng 0.6004 → quy trình tái lập được (`deterministic: true`).

## 3. Cấu hình suy luận cuối (quét trên 3 seed, chọn theo trung bình valid v2c)

| imgsz | TTA | val mean ± std | test mean ± std |
|---|---|---|---|
| 640 | không | 0.6219 ± 0.0047 | 0.5876 ± 0.0170 |
| 640 | có | 0.6303 ± 0.0206 | 0.5889 ± 0.0073 |
| 800 | không | 0.6421 ± 0.0042 | 0.5855 ± 0.0157 |
| **800** | **có** | **0.6539 ± 0.0067** | **0.6044 ± 0.0204** |
| 960 | không | 0.6063 ± 0.0130 | 0.5572 ± 0.0117 |
| 960 | có | 0.6395 ± 0.0141 | 0.5991 ± 0.0176 |

- Chọn trên valid (quy tắc hòa 0.005 chốt trước): **imgsz 800 + TTA**, cách cấu hình thứ hai (800 không TTA) 0.012 nên không hòa.
- Trên test, cấu hình đã chọn cũng là cao nhất: **0.6044 ± 0.0204**, tức TTA thêm +0.019 so với 800 không TTA.
- Ở seed 42 riêng lẻ (ngày 2), valid chọn 960 + TTA; khi lấy trung bình 3 seed thì 800 + TTA thắng rõ → chọn theo nhiều seed ổn định hơn.

## 4. Kết luận sau 3 ngày

| | mAP50-95 test (mean ± std, 3 seed) |
|---|---|
| Baseline E0 (v2a, 640, không TTA) | 0.5703 ± 0.0085 |
| E2 huấn luyện (v2c, 800, không TTA) | 0.5855 ± 0.0157 (+0.015) |
| **E2 + suy luận 800 + TTA (cấu hình cuối)** | **0.6044 ± 0.0204 (+0.034)** |

- Cải tiến đến từ hai nguồn: **imgsz 800 khi train** (+0.015, chủ yếu lớp `no helmet` và độ chặt box)
  và **TTA khi suy luận** (+0.019). So công bằng hơn: E0 + TTA chỉ có một seed (E6: 0.5857), nên phần lợi do TTA
  ở E0 chưa đo trên 3 seed — ghi vào hạn chế.
- Không giúp: bỏ ảnh chân dung (E7), aug mạnh (E3, E3b), freeze backbone (E10), YOLO11s (E11).
- Nút cổ chai còn lại: **vật thể nhỏ** (P/R small ~0.25) và nhãn test có thể thiếu (`FP:possible_missing_label` 15–18 box).

## 5. Việc cho ngày 4

1. Báo cáo: bảng tổng kết (`docs/results/summary_table.md`), biểu đồ `compare_map.png`, bảng suy luận ở mục 3, ảnh FP/FN
   từ `docs/eval/final_e2_s42/` và `docs/eval/e2/images/`.
2. Demo dự đoán với `weights/e2_s42.pt`, imgsz 800, `augment=True`, conf theo `conf_sweep` của E2.
3. Phần hạn chế: n = 3 seed, test chỉ 75 ảnh / 88 box (std test 0.02), các thí nghiệm ablation chỉ 1 seed,
   nhãn test có thể thiếu (không sửa để giữ quy trình).
