# Kết quả Ngày 2 — chống overfit trên nền E2 (data v2c, imgsz 800)

Tập test chung: test v2, 75 ảnh / 88 box. Seed 42. Mốc so sánh: **E2 = 0.6004** (cấu hình thắng sau ngày 1).
Nguồn: `results/experiments.csv`, `docs/eval/{e2,e3,e10,e2_sweep}/`, `runs/{e2,e3,e10_freeze}_s42/results.csv`.

## 1. Bảng tổng hợp

| ID | Thay đổi so với E2 | P | R | mAP50 | **mAP50-95** | helmet mAP50-95 | no helmet mAP50-95 | Δ so với E2 |
|---|---|---|---|---|---|---|---|---|
| E2 | — (v2c, 800) | 0.879 | 0.787 | 0.831 | **0.6004** | 0.547 | 0.654 | — |
| E3 | aug tuned (mosaic .8, mixup .1, scale .6, degrees 10, shear 2…) | 0.832 | 0.830 | 0.815 | **0.5816** | 0.483 | 0.680 | **−0.019** |
| E10 | freeze 10 layer backbone | 0.865 | 0.769 | 0.781 | **0.5564** | 0.499 | 0.614 | **−0.044** |

## 2. Lỗi tại conf 0.25 (src.modeling.analyze)

| ID | TP / FP / FN | small P / R (FP, FN) | helmet P / R | no helmet P / R |
|---|---|---|---|---|
| E0 | 69 / 27 / 19 | 0.22 / 0.28 (18, 13) | 0.65 / 0.76 | 0.89 / 0.83 |
| E2 | 68 / 29 / 20 | 0.23 / 0.28 (17, 13) | 0.61 / 0.71 | 0.90 / 0.90 |
| E3 | **74 / 25 / 14** | **0.35 / 0.39** (13, 11) | 0.67 / 0.79 | 0.93 / 0.93 |
| E10 | 68 / 23 / 20 | 0.31 / 0.22 (9, 14) | 0.70 / 0.71 | 0.90 / 0.90 |

## 3. Diễn giải

### E2 không cải thiện nhóm box nhỏ ở conf 0.25
- E2 hơn E0 +0.030 mAP50-95, nhưng ở ngưỡng 0.25 số lỗi gần như y hệt E0 (small vẫn 5 TP / 17 FP / 13 FN).
- → Lợi ích của imgsz 800 nằm ở **độ chính xác vị trí box** (mAP50-95 tăng mạnh hơn mAP50: +0.030 so với +0.015)
  và lớp `no helmet` (0.60 → 0.65), không phải ở việc bắt thêm mũ nhỏ.

### E3 (aug mạnh): phát hiện nhiều hơn nhưng box kém chặt → mAP50-95 giảm
- Ở conf 0.25 E3 tốt nhất: TP 74 (+6), FN 14 (−6), FP 25 (−4); nhóm small P/R 0.35 / 0.39 (tốt nhất từ trước tới giờ).
- Nhưng mAP50 0.815 và đặc biệt **helmet mAP50-95 giảm 0.547 → 0.483** → box mũ kém khớp ở IoU cao.
- Đường học: best epoch 95/100, train box loss 0.73 (E2: 0.40) → **chưa hội tụ**: augmentation mạnh làm bài toán khó hơn,
  100 epoch không đủ. Overfit giảm rõ (khoảng cách train–val nhỏ hơn) nhưng đổi lại underfit.
- Kết luận: giả thuyết "aug mạnh chống overfit" đúng một phần (ít overfit, bắt được nhiều hơn), nhưng trong ngân sách 100 epoch
  không cải thiện chỉ số chính. Hướng có thể thử: E3 với 150 epoch (E3b, chỉ đổi epoch so với E3).

### E10 (freeze backbone): giảm rõ → bác bỏ
- −0.044; dừng sớm ở epoch 69 (best 39), val box loss không tốt hơn E2.
- Backbone COCO cần được tinh chỉnh cho mũ bảo hiểm nhỏ ở cảnh giao thông; đóng băng làm mất khả năng thích nghi đặc trưng.
  Ít FP hơn (23) nhưng không tăng TP → mô hình "dè dặt" hơn chứ không giỏi hơn.

### Quét suy luận cho E2 (chọn theo valid v2c)
| Cấu hình | val mAP50-95 | test mAP50-95 |
|---|---|---|
| 800, không TTA (mặc định) | 0.6427 | 0.6004 |
| 800 + TTA | 0.6510 | 0.6277 |
| **960 + TTA (chọn theo val)** | **0.6514** | **0.6167** |

- Theo quy tắc đã chốt (chọn theo val), cấu hình suy luận của E2 là **960 + TTA → test 0.6167 (+0.016 so với không TTA)**.
- 800 + TTA chỉ kém 0.0004 trên val và nhanh hơn (2.5 s so với 3.7 s), test lại cao hơn (0.6277) — nhưng đổi lựa chọn
  sau khi đã nhìn test là chọn theo test, nên **không dùng 0.6277 làm số chính thức**; chỉ ghi lại để đối chiếu.
- **Quy tắc bổ sung cho các lần quét sau (chốt trước khi chạy):** nếu chênh lệch val giữa hai cấu hình < 0.005 thì chọn
  imgsz nhỏ hơn (nhanh hơn).
- TTA giúp ổn định ở cả hai mô hình (E0, E2): +0.01–0.03 trên test.

## 4. Quyết định

- **Giữ E2 (v2c, imgsz 800, aug gốc, không freeze) là cấu hình thắng.** Cả E3 và E10 đều không vượt E2.
- E5 (YOLOv8m) nếu chạy phải dùng **aug của E2**, không dùng aug của E3 như config hiện tại.

## 5. Việc tiếp theo (ngày 3)

| Thứ tự | Việc | Ghi chú | T4 |
|---|---|---|---|
| 1 | **E11**: YOLO11s trên nền E2 | `e11_yolo11s` + `--override imgsz=800 batch=10` | ~25' |
| 2 | (tùy chọn) **E3b**: E3 + 150 epoch | kiểm tra E3 có vượt E2 khi đủ epoch không | ~40' |
| 3 | **E9**: thêm seed 0, 1 cho cấu hình thắng (E2, hoặc E11/E3b nếu vượt E2 > 0.01) | để có mean ± std | ~50' |
| 4 | quét suy luận + analyze cho cấu hình cuối | áp quy tắc chọn theo val | ~10' |
