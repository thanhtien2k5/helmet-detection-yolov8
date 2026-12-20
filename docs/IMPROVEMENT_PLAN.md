# Chiến lược cải tiến mô hình (sau E0)

Tài liệu này chốt **cải tiến gì, theo thứ tự nào, vì sao, đo bằng gì và khi nào coi là thành công**.
Mọi kết luận đều dựa trên bằng chứng của E0 (`docs/eval/e0/error_analysis.md`, `runs/e0_s42/results.csv`).

## 1. Hiện trạng E0 (baseline, test v2: 75 ảnh / 88 box)

| Chỉ số | 3 seed (42, 0, 1) |
|---|---|
| P / R | 0.8166 / 0.8088 |
| mAP50 | 0.8082 |
| **mAP50-95** | **0.5707 ± 0.0064** |
| helmet mAP50-95 | 0.5399 ± 0.0214 (P 0.716 / R 0.742) |
| no helmet mAP50-95 | 0.602 (P 0.918 / R 0.876) |

Ở ngưỡng conf 0.25 (seed 42): TP 69 / FP 27 / FN 19 — P 0.719 / R 0.784 / F1 0.750.
Theo kích thước box GT: **small (<1% ảnh) P 0.217 / R 0.278**; medium/large P 0.86–0.94, R 0.89–1.00.

## 2. Ba nút cổ chai được chẩn đoán

### A. Vật thể nhỏ (bottleneck số 1)
18 box GT nhỏ gây 18 FP + 13 FN; 18/27 FP có tag `tiny`, 13/19 FN có tag `tiny`.
Box helmet nhỏ ở xa, sát mép, trong cảnh đông (7 FN `crowded`). Ở imgsz 640, box <1% ảnh chỉ ~2–5 px ở tầng đặc trưng P3/P4.

### B. Overfitting (bằng chứng từ chính lần chạy E0)
| epoch | train box_loss | train cls_loss | val box_loss | val cls_loss | val mAP50-95 |
|---|---|---|---|---|---|
| 31 | 0.863 | 0.765 | 0.959 | 0.736 | 0.614 |
| 51 | 0.687 | 0.542 | 0.897 | 0.716 | 0.636 |
| 71 | 0.554 | 0.422 | 0.855 | 0.599 | 0.683 |
| 83 (best) | 0.506 | 0.385 | 0.819 | 0.567 | **0.701** |
| 100 | 0.386 | 0.259 | 0.832 | 0.549 | 0.701 |

Train loss tiếp tục giảm trong khi val loss đi ngang từ epoch ~70 → **học thêm epoch không còn giúp**;
giải pháp phù hợp là tăng cường dữ liệu / regularization, không phải kéo dài train.

### C. Dữ liệu & chọn checkpoint
- v2a train còn 209 ảnh chân dung (221 box `no helmet`) → lệch lớp: 270 helmet / 353 no-helmet, trong khi test là 58/30. v2b (bỏ chân dung) cho 270/132 — **gần tỉ lệ test hơn**.
- v2a valid còn 36 ảnh chân dung → val mAP50-95 0.704 nhưng test 0.573; checkpoint `best.pt` đang được chọn trên tập lệch miền → có thể không phải checkpoint tốt nhất cho test.
- Trần trên của thang đo: 14/27 FP có conf ≥ 0.5 và không gần GT nào — qua kiểm tra ảnh (145, 155, 169, 487) là **nhãn test thiếu/sai**. Không sửa test; mọi cải tiến thật phải thể hiện ở các ca không thuộc nhóm này (nhất là box nhỏ).

## 3. Lộ trình cải tiến (bản chỉnh 2026-12-19: dữ liệu trước, ~4 ngày)

Nguyên tắc:
- Mỗi thí nghiệm chỉ đổi **một biến** so với **cấu hình thắng của bước trước** (không phải luôn so với E0) → chuỗi
  E0 → dữ liệu → độ phân giải → regularization/aug → kiến trúc.
- Cùng test v2 (75 ảnh / 88 box). Seed 42 cho thí nghiệm dò; **3 seed (42, 0, 1) cho cấu hình cuối**.
- Mọi lựa chọn (dữ liệu, imgsz suy luận, TTA, ngưỡng conf) dựa trên **valid sạch** (v2b/v2c), không dựa trên test.
- Tất cả thí nghiệm train dùng 100 epoch / patience 30 / close_mosaic 15 như E0 (đã sửa E2, E3, E5 cho khớp).

| Bước | ID | Config | Data | Thay đổi | Nhắm vào | T4 |
|---|---|---|---|---|---|---|
| 1. Dữ liệu | **E7** | `e7_data_v2b` | v2b | bỏ chân dung khỏi train + valid | lệch miền, lệch lớp | ~15' |
| | **E8** | `e8_data_v2c` | v2c | chỉ thay valid bằng valid sạch | chọn checkpoint sai | ~15' |
| | **E6** | `src.modeling.sweep_infer` | v2a/v2c | E0: imgsz 640/800/960 × TTA, không train | vật thể nhỏ | ~10' |
| → chốt | **D\*** | | | dữ liệu thắng trong {v2a (E0), v2c (E8), v2b (E7)} | | |
| 2. Độ phân giải | **E2** | `e2` | D\* | imgsz 800, batch 10 | vật thể nhỏ | ~50' |
| 3. Chống overfit | **E3** | `e3` | D\* | + aug tuned (mosaic .8, mixup .1, scale .6, degrees 10, shear 2) | overfit, cảnh đông | ~50' |
| | **E10** | `e10_freeze` | D\* | + `freeze: 10` (đóng băng backbone COCO) | overfit trên dataset nhỏ | ~15–40' |
| 4. Kiến trúc | **E11** | `e11_yolo11s` | D\* | YOLOv8s → YOLO11s | kiến trúc | ~20–50' |
| | E5 | `e5` | D\* | YOLOv8m @ 800 (chỉ nếu còn GPU) | năng lực mô hình | ~70–90' |
| 5. Tổng hợp | **E9** | cấu hình thắng | D\* | 3 seed + cấu hình suy luận tốt nhất (E6 / sliced) | | ~1.5–2.5h |
| Tùy chọn | — | — | — | relabel train có hỗ trợ của model; sliced inference (SAHI-style) | box nhỏ thiếu nhãn | công người |

E10/E11/E5 viết sẵn theo nền E0 (640, aug gốc); khi chạy sẽ áp lên cấu hình thắng bằng
`--data <D*>` và `--override imgsz=... ` (hoặc tạo file config mới nếu thắng E3).

**Quy tắc chốt D\*** (sau ngày 1):
- So sánh mAP50-95 test của E7, E8 với E0 (0.5707 ± 0.0064).
- E8 − E0 = hiệu ứng valid sạch (chọn checkpoint); E7 − E8 = hiệu ứng bỏ chân dung khỏi train.
- Chọn dữ liệu cao nhất nếu hơn E0 > 0.01; nếu chênh ≤ 0.01 thì vẫn ưu tiên **valid sạch** (v2c hoặc v2b) vì
  checkpoint và mọi lựa chọn sau được chọn trên tập cùng miền với test — đây là lựa chọn về phương pháp, không phải về số.

**Điểm dừng:** nếu hết ngày 2 mà không thí nghiệm nào tăng > 0.01, dừng dò và dùng cấu hình tốt nhất hiện có cho E9;
kết quả âm vẫn đưa vào báo cáo.

**Đã bỏ label smoothing** khỏi lộ trình: loss phân loại của YOLOv8/11 detection không dùng tham số này
(chưa xác nhận được nó có tác dụng cho detection) → thay bằng E10 freeze backbone, cũng nhắm vào overfit.

## 4. Lịch dự kiến

| Ngày | Việc | GPU |
|---|---|---|
| 1 | E7, E8, E6 → phân tích nhanh → chốt D\* | ~45' |
| 2 | E2, E3, E10 trên D\* | ~2h |
| 3 | E11 (+ E5 nếu còn quota) → E9 3 seed | ~2.5–3h |
| 4 | analyze cấu hình cuối, report_tables, báo cáo, demo predict | ~15' |

## 5. Chủ động không làm

- **Sửa nhãn test rồi đánh giá lại**: làm đẹp số nhưng vi phạm quy trình. Chỉ ghi vào hạn chế của báo cáo.
- **Chọn ngưỡng conf / imgsz suy luận dựa trên test**: chọn trên valid sạch, test chỉ để báo cáo.
- **Thêm dữ liệu ngoài không rõ license** hoặc ảnh dễ gây lệch miền.
- **E1 (150 epoch)**: val bão hòa từ epoch ~70, chỉ tăng overfit.

## 6. Tiêu chí coi là "cải tiến thành công"

1. mAP50-95 tốt hơn baseline trên **cùng test v2**, chênh > 0.01 khi có ≥ 2 seed, hoặc thắng rõ trong bootstrap CI.
2. Chỉ ra được loại lỗi nào giảm: per-class, per-size (nhất là small), `conf_sweep`, ảnh FP/FN.
3. Tái lập được: config + lệnh chạy + weights + dòng trong `results/experiments.csv`.
4. Kết quả âm cũng là kết luận: ví dụ E2 không giúp → nút cổ chai không nằm ở độ phân giải.

## 7. Notebook

`notebooks/Helmet_Colab.ipynb` (sinh bằng `python scripts/make_notebook.py`) có phần **"Ngày 1"** chạy lần lượt
E7 → E8 → E6 → bảng so sánh, mỗi bước tự backup lên Drive; và biến `DATA_BEST` dùng cho các bước sau khi đã chốt D\*.

## 8. Nhật ký kết quả

- **Ngày 1 (2026-12-19)** — chi tiết: `docs/results/day1_findings.md`.
  E7 (v2b) 0.5060 (−0.064, bác bỏ giả thuyết bỏ chân dung); E8 (v2c) 0.5634 (≈ E0); E6: 800 + TTA +0.012 trên E0;
  E2 (v2c, 800) **0.6004 (+0.030)**. Chốt **D\* = v2c**, cấu hình thắng hiện tại = **E2**.
- **Ngày 2** — chi tiết: `docs/results/day2_findings.md`.
  E3 (E2 + aug tuned) 0.5816 (−0.019; bắt được nhiều hơn, nhóm small tốt nhất, nhưng box kém chặt, chưa hội tụ ở epoch 100);
  E10 (freeze 10) 0.5564 (−0.044, bác bỏ). Quét suy luận E2: chọn theo val 960 + TTA → test 0.6167.
  **Giữ E2 là cấu hình thắng.** Ngày 3: E11 (YOLO11s), tùy chọn E3b (150 epoch), E9 seed 0/1.
- **Chuẩn bị ngày 3** — notebook Phần 4C: E11 (YOLO11s, override imgsz=800 batch=10), E3b (`e3b_150ep`), E5 (tắt mặc định,
  đã đổi sang aug của E2), chọn WINNER (hơn E2 > 0.01 mới thay), E9 seed 0/1, quét suy luận trên 3 seed.
  Quy tắc chọn suy luận chốt trước: trung bình val 3 seed, chênh < 0.005 coi là hòa → imgsz nhỏ nhất, ưu tiên không TTA
  (`src/modeling/sweep_infer.py --tie-tol 0.005`).
- **Ngày 3** — chi tiết: `docs/results/day3_findings.md`.
  E11 (YOLO11s) 0.5818 (−0.019; recall cao hơn, box kém chặt); E3b (E3 + 150 epoch) 0.5543 (−0.046, bác bỏ "E3 chưa hội tụ").
  **WINNER = E2.** E9: E2 3 seed **0.5855 ± 0.0157** so với E0 0.5703 ± 0.0085 (+0.015; t ≈ 1.5, chưa chắc chắn thống kê).
  Suy luận chọn theo trung bình val 3 seed: **800 + TTA → test 0.6044 ± 0.0204 (+0.034 so với E0)**.
  Chạy trên 2 tài khoản Colab T4 (hết quota giữa chừng); seed 42 của E2 train lại cho đúng 0.6004 → tái lập được.
  Ngày 4: báo cáo + demo dự đoán.
- **Đánh giá triển khai thực tế** (laptop RTX 3060, chỉ suy luận) — chi tiết: `docs/results/deployment_eval.md`.
  Bootstrap cặp: E2 + TTA hơn E0 +0.031 [+0.008, +0.054]. Độ bền: còn 84% mAP ở biến dạng mức vừa; yếu nhất mờ chuyển động và người ở xa;
  TTA là thứ giữ độ bền. Tốc độ: 32 FPS (800 + TTA, GPU laptop), 4 FPS trên CPU. Ngưỡng: giữ 0.25; 0.06 cho cảnh báo có người duyệt.
- **Ngày 4 (chuẩn bị)** — báo cáo `docs/report/BAO_CAO.md` theo 12 mục của rubric (còn chỗ [ĐIỀN]: nhóm, nguồn dữ liệu,
  phân công, ảnh chụp giao diện); hình `docs/report/figures/` (sinh bằng `scripts/make_report_figures.py`);
  `src/demo/predict.py` mặc định dùng cấu hình cuối (e2_s42, 800, TTA); giao diện web `app.py` (Gradio 6.34, đã chạy thử).
- **Ngày 4 (demo)** — `src/demo/realtime.py` (webcam / video / RTSP, 31 FPS với TTA, 82 FPS không TTA, tùy chọn theo vết + bỏ phiếu);
  `app.py` thiết kế lại theo mẫu Horizon UI: so sánh E0 và E2 cạnh nhau trên ảnh và webcam. Sửa lỗi sập Gradio trên
  Python 3.15: mọi thao tác torch chạy trong một luồng suy luận cố định.
- **Ngày 4 (tối ưu FPS demo)** — `src/demo/realtime.py --compare` (E0 | E2 cạnh nhau, fp16, 44 FPS; TTA 17 FPS);
  tab webcam của `app.py`: thu khung 640 px + fp16 + TTA mặc định tắt (máy chủ 17,7 → 39,9 khung/s).
- **Ngày 4 (giao diện)** — `app.py` thành trang web một trang "HelmetVision": nav, hero (ảnh nhận diện thật), KPI, demo so sánh,
  quy trình, bảng kết quả + biểu đồ, footer; chạy trước 8 ảnh mẫu khi khởi động. Ảnh báo cáo: `fig_web.jpg`, `fig_demo.jpg`.
