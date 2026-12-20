# Kết quả Ngày 1 — thí nghiệm dữ liệu (E7, E8), quét suy luận (E6) và E2

Tập test chung: test v2, 75 ảnh / 88 box (v2a, v2b, v2c dùng chung tập test này). Seed 42 trừ khi ghi khác.
Nguồn số liệu: `results/experiments.csv`, `docs/eval/{e7,e8,e6_e0_sweep}/`, `runs/*/results.csv`.

## 1. Bảng tổng hợp

| ID | Data | imgsz | P | R | mAP50 | **mAP50-95** | helmet mAP50-95 | no helmet mAP50-95 | Δ so với E0 (0.5703) |
|---|---|---|---|---|---|---|---|---|---|
| E0 (3 seed) | v2a | 640 | 0.833 | 0.823 | 0.815 | **0.5703 ± 0.0069** | 0.544 | 0.60 | — |
| E7 | v2b | 640 | 0.887 | 0.786 | 0.816 | **0.5060** | 0.449 | 0.563 | **−0.064** |
| E8 | v2c | 640 | 0.864 | 0.747 | 0.818 | **0.5634** | 0.501 | 0.626 | −0.007 (trong nhiễu) |
| E2 | v2c | 800 | 0.879 | 0.787 | 0.831 | **0.6004** | 0.547 | 0.654 | **+0.030** (so với E8: +0.037) |

Lưu ý: E0 seed 0 và 1 đã được chạy lại một lần nữa trên Colab (mAP50-95 0.5768 / 0.5607, gần như trùng
lần đầu 0.5767 / 0.5619) — cho thấy kết quả tái lập tốt; bảng dùng lần chạy mới nhất.

## 2. Diễn giải

### E8 − E0 = hiệu ứng valid sạch (chọn checkpoint): ≈ 0
- −0.007, nhỏ hơn độ lệch giữa các seed của E0 (±0.0069) → **không có khác biệt có ý nghĩa** về tổng thể.
- Valid sạch chọn checkpoint sớm hơn (best epoch 55 so với 82, dừng sớm ở epoch 85): valid v2c chỉ 70 ảnh nên val mAP dao động.
- Theo kích thước: nhóm small R tăng 0.28 → 0.44 (TP 5 → 8) nhưng FP tăng 18 → 22 → đổi recall lấy precision, không phải cải thiện thật.

### E7 − E8 = hiệu ứng bỏ ảnh chân dung khỏi train: **−0.057 (giả thuyết bị bác bỏ)**
- Giả thuyết ban đầu: bỏ chân dung cho dữ liệu cùng miền, cân bằng lớp giống test → tốt hơn. Thực tế **giảm mạnh**.
- Train giảm 550 → 341 ảnh (−38%); lớp `helmet` giảm nhiều nhất (0.501 → 0.449); dừng sớm ở epoch 75 (best 45),
  val loss cao hơn rõ (val cls 1.07 so với 0.68 của E8) → thiếu dữ liệu, overfit nhanh hơn.
- Kết luận: với dataset nhỏ, **số lượng dữ liệu quan trọng hơn độ "thuần miền"**; ảnh chân dung vẫn cung cấp đặc trưng
  người/đầu có ích. Giữ ảnh chân dung trong train.

### E6 — quét suy luận trên E0 (chọn theo valid v2c)
- Chọn theo val: **imgsz 800 + TTA** (val 0.6608 so với 0.6436 ở 640 không TTA).
- Trên test (chỉ để báo cáo): 0.5857 so với 0.5734 → **+0.012 không cần train lại**.
- TTA giúp ở mọi độ phân giải; tăng imgsz lúc test mà không TTA lại kém hơn (800: 0.529, 960: 0.513) vì mô hình train ở 640.

### E2 — imgsz 800 khi train (trên v2c)
- **0.6004**: +0.037 so với E8 (bước trước, cùng data v2c) và +0.030 so với E0 — gấp ~4 lần độ lệch seed → nhiều khả năng là cải thiện thật,
  cần xác nhận bằng seed 0/1 ở E9.
- Cả hai lớp đều tăng (helmet 0.501 → 0.547, no helmet 0.626 → 0.654); P và R đều tăng so với E8.
- Còn overfit: best epoch 70, train box loss 0.395 so với val 0.891 → hợp lý để thử E3 (aug) và E10 (freeze) trên nền E2.
- Chưa có phân tích lỗi theo kích thước cho E2 (cần chạy `src.modeling.analyze` để xem nhóm small có cải thiện không).

## 3. Quyết định

- **D\* = `configs/data_v2c_resolved.yaml`** (train v2a + valid sạch v2b + test v2a):
  E8 ≈ E0 (chênh ≤ 0.01) → theo quy tắc, ưu tiên valid sạch vì checkpoint và mọi lựa chọn sau được chọn trên tập cùng miền với test.
  v2b bị loại vì kém rõ (−0.064).
- **Cấu hình thắng hiện tại: E2 (v2c, 800)** = nền cho ngày 2.
- **Cấu hình suy luận:** sẽ quét lại imgsz × TTA cho cấu hình cuối (kết quả E6 là của mô hình train ở 640).

## 4. Việc tiếp theo (ngày 2)

| Thứ tự | Việc | Ghi chú |
|---|---|---|
| 1 | `src.modeling.analyze` cho E2 | xem nhóm small, FP/FN so với E0/E8 |
| 2 | E3 trên v2c | = E2 + aug tuned (config `e3` đã là 800, batch 10) |
| 3 | E10 trên v2c | `e10_freeze` + `--override imgsz=800 batch=10` (áp lên nền E2) |
| 4 | quét suy luận cho E2 | 640/800/960 × TTA, chọn theo valid v2c |
