# Phân tích kết quả và lỗi — E0 (baseline trên dữ liệu v2a)

- Weights chính: `weights/e0_s42.pt` (seed 42); đã chạy thêm seed 0 và 1.
- Dữ liệu: `configs/data_v2a_resolved.yaml` — train 550 / valid 106 / test 75 ảnh giao thông.
- Cấu hình: YOLOv8s, 640, 100 epoch, batch 16.
- Tập test: 75 ảnh, 88 box GT (58 `helmet`, 30 `no helmet`), 21 ảnh không có nhãn.

## 1. Kết quả 3 seed trên tập test v2 (75 ảnh)

| seed | P | R | mAP50 | mAP50-95 | helmet P | helmet R | helmet mAP50-95 |
|---|---|---|---|---|---|---|---|
| 42 | 0.8177 | 0.8135 | 0.8094 | 0.5734 | 0.7102 | 0.7604 | 0.5571 |
| 0 | 0.8082 | 0.8460 | 0.8143 | 0.5767 | 0.7143 | 0.7586 | 0.5528 |
| 1 | 0.8239 | 0.7670 | 0.8008 | 0.5619 | 0.7224 | 0.7069 | 0.5097 |
| **TB ± độ lệch chuẩn** | **0.8166** | **0.8088** | **0.8082** | **0.5707 ± 0.0064** | **0.7156** | **0.7420** | **0.5399 ± 0.0214** |

- mAP50-95 dao động nhỏ giữa seed (±0.0064), nhưng **lớp `helmet` dao động lớn hơn (±0.0214)** — seed 1 kém rõ rệt ở lớp này (0.5097).
- Lớp `no helmet` mạnh hơn hẳn: P 0.918 / R 0.876 / mAP50 0.884 / mAP50-95 0.602.
- Không nên kết luận một cải tiến là "tốt hơn" nếu chênh lệch mAP50-95 nhỏ hơn ~0.006–0.01 mà chưa chạy thêm seed.

## 2. Lỗi tại ngưỡng conf = 0.25 (seed 42)

- TP 69 / FP 27 / FN 19 trên 88 box GT.
- Precision **0.719**, Recall **0.784**, F1 **0.750**.
- Khoảng tin cậy 95% (bootstrap 1000 lần theo ảnh): P [0.618, 0.824], R [0.667, 0.913], F1 [0.670, 0.839].
- 24/75 ảnh có ít nhất 1 lỗi.

### Theo lớp

| lớp | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 44 | 24 | 14 | 0.647 | 0.759 | 0.698 |
| no helmet | 25 | 3 | 5 | 0.893 | 0.833 | 0.862 |

→ FP tập trung gần như hoàn toàn ở lớp `helmet` (24/27).

### Theo kích thước box GT

| nhóm | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small (<1% ảnh) | 5 | 18 | 13 | 0.217 | 0.278 | 0.244 |
| medium (1–8%) | 49 | 8 | 6 | 0.860 | 0.891 | 0.875 |
| large (>8%) | 15 | 1 | 0 | 0.938 | 1.000 | 0.968 |

→ **Vật thể nhỏ là điểm yếu số 1**: chỉ 18 box GT nhỏ nhưng gây ra 18 FP và 13 FN. Nếu loại nhóm nhỏ, model gần như đã tốt (P/R ~0.86–0.94).

## 3. Nguyên nhân lỗi tự động (seed 42, conf 0.25)

| tag | FP | FN |
|---|---|---|
| `tiny` (diện tích <1%) | 18 | 13 |
| `possible_missing_label` (conf ≥ 0.5, không gần GT nào) | 14 | — |
| `edge` (box sát mép ảnh) | 9 | 2 |
| `crowded` (ảnh có ≥ 5 GT) | — | 7 |
| `low_conf` (< 0.35) | 6 | — |
| `near_miss` (IoU 0.3–0.5) | 1 | — |
| `none` (không gắn tag) | — | 5 |

Lưu ý: tag chỉ để định hướng, không phải kết luận cuối cùng.

## 4. Phân tích định tính (ảnh trong `docs/eval/e0/images/`)

- **`163_jpg.rf.0c741...jpg` — 7 FN + 1 FP, ảnh tệ nhất.** Cảnh đường đông, nhiều người đi xe máy, có trẻ em không đội mũ; box nhỏ và sát mép. Model bỏ sót phần lớn người đi đường, chỉ bắt được 4 TP. Đây là ca `crowded` + `tiny` + `edge` điển hình.
- **`487_jpg.rf.14c708...jpg` — 5 FP, 0 TP.** Ảnh nhóm shipper đội mũ bảo hiểm đồng phục; model phát hiện đúng nhiều mũ (conf 0.69–0.78) nhưng nhãn GT chỉ gán một phần → FP do **thiếu nhãn**, không phải model sai.
- **`155_jpg.rf.73af98...jpg` — 3 FP.** Người đội mũ ở bên phải bị bỏ nhãn (FP conf 0.91); một phần ảnh còn sát mép.
- **`169_jpg.rf.3a9e7e...jpg` — 1 FP conf 0.90.** Người đội mũ xanh Grab có thật nhưng bị gán nhãn `no helmet` (đã thấy trong audit nhãn) → FP là lỗi nhãn.
- **`145_jpg.rf.b0d697...jpg` — 1 FP conf 0.91.** Người đội mũ xanh ở mép trái không được gán nhãn.
- **`92_jpg.rf.7c323f...jpg`, `5_...`, `78_...`, `42_...`, `43_...` — FN.** Người đội mũ nhỏ/che khuất, bị bỏ sót hoàn toàn hoặc chỉ được phát hiện ở conf thấp.
- **`60_...`, `176_...`, `822_...`, `824_...`, `7_...` — FP.** Vật thể nhỏ, sát mép hoặc nhiễu nền.

Tóm lại, 14/27 FP (52%!) có conf ≥ 0.5 và không gần GT nào — phần lớn là **nhãn test thiếu/sai** (đã xác nhận bằng mắt ở 145, 155, 169, 487). Điều này đặt **trần trên** cho mọi chỉ số trên tập test hiện tại: model có thể đúng nhưng vẫn bị tính FP/FN.

## 5. Ngưỡng confidence

Từ `conf_sweep.csv` (seed 42):

- conf 0.25: P 0.719 / R 0.784 / F1 0.750.
- conf 0.50: P 0.808 / R 0.716 / F1 **0.759** (F1 cao nhất trong dải khảo sát).
- Trong dải 0.05–0.70, precision không đạt 0.90.

→ Nếu mục tiêu là cảnh báo vi phạm (hạn chế báo nhầm), dùng conf ~0.45–0.50; nếu ưu tiên không bỏ sót, dùng conf ~0.25. Báo cáo nên nêu rõ ngưỡng chọn và lý do.

## 6. Một phát hiện về quy trình: valid của v2a còn chứa ảnh chân dung

- v2a giữ 209 ảnh chân dung trong train và **36 ảnh chân dung trong valid** (39 box `no helmet`), vì chỉ làm sạch test.
- Trong khi đó test v2 **không còn ảnh chân dung nào** (75 ảnh giao thông, 88 box).
- Hệ quả: val mAP50-95 tốt nhất trong lúc train là **0.7037** (epoch 82), nhưng test mAP50-95 chỉ **0.5734** — khoảng cách ~0.13 điểm chủ yếu do valid chứa ảnh chân dung dễ đoán. Việc chọn `best.pt` theo val bị lệch một phần sang nhóm ảnh không đại diện.
- Đây là hạn chế chung của E0–E5 (cùng dùng valid v2a), nên **các so sánh giữa các cấu hình vẫn công bằng với nhau**; còn E7 chạy trên v2b (không chân dung ở cả train và valid) sẽ vừa kiểm tra tác động của dữ liệu nhiễu, vừa cho thấy ảnh hưởng của việc làm sạch valid.
- Không sửa nhãn test ngay. Nếu muốn sửa (ví dụ 487, 145, 155, 169) thì phải ghi vào `docs/audit/corrections.csv`, tạo phiên bản test mới và **đánh giá lại toàn bộ cấu hình** — chỉ làm khi còn thời gian.

## 7. Hàm ý cho các thí nghiệm tiếp theo

| Ưu tiên | Thí nghiệm | Lý do từ phân tích lỗi |
|---|---|---|
| 1 | **E1** (150 epoch) | best epoch 82/100, val đi ngang cuối; kiểm tra mô hình còn học thêm được không |
| 2 | **E2** (imgsz 800, batch 10) | nhóm box nhỏ P 0.217 / R 0.278; 18 FP + 13 FN nhỏ |
| 3 | **E3** (augmentation tuned) | nhiều FN ở cảnh đông, nhiều góc độ; cần `scale`, `degrees`, `translate` |
| 4 | **E7** (v2b, bỏ chân dung) | kiểm tra ảnh chân dung trong train có làm mô hình lệch khỏi miền giao thông không |
| 5 | E4/E5 (960, YOLOv8m) | chỉ chạy nếu E2 còn cải thiện rõ hoặc còn thời gian |

Tiêu chí đánh giá: mAP50-95 trên test v2 (75 ảnh, 88 box) + các chỉ số theo lớp/kích thước + CI bootstrap. Chênh lệch nhỏ hơn 0.01 cần thêm seed trước khi kết luận.
