# Bang so sanh thi nghiem

Baseline: `e0`.

| exp | data | seeds | model | imgsz | epochs | P | R | mAP50 | mAP50-95 | helmet P | helmet R | helmet mAP50-95 | d mAP50-95 vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e7_data_v2b | v2b | 1 | yolov8s.pt | 640 | 100 | 0.8869 | 0.7862 | 0.8164 | 0.5060 | 0.8197 | 0.6724 | 0.4488 | -0.0643 |
| e3b_150ep | v2c | 1 | yolov8s.pt | 800 | 150 | 0.8298 | 0.8115 | 0.8130 | 0.5543 | 0.7304 | 0.7476 | 0.4549 | -0.0160 |
| e10_freeze | v2c | 1 | yolov8s.pt | 800 | 100 | 0.8647 | 0.7690 | 0.7805 | 0.5564 | 0.8022 | 0.6379 | 0.4992 | -0.0138 |
| e8_data_v2c | v2c | 1 | yolov8s.pt | 640 | 100 | 0.8643 | 0.7465 | 0.8178 | 0.5634 | 0.7711 | 0.7414 | 0.5008 | -0.0069 |
| e0 | v2a | 3 | yolov8s.pt | 640 | 100 | 0.8331 | 0.8227 | 0.8153 | 0.5703 +- 0.0069 | 0.7405 | 0.7788 | 0.5443 | +0.0000 |
| e3 | v2c | 1 | yolov8s.pt | 800 | 100 | 0.8315 | 0.8298 | 0.8148 | 0.5816 | 0.6994 | 0.7759 | 0.4830 | +0.0113 |
| e11_yolo11s | v2c | 1 | yolo11s.pt | 800 | 100 | 0.8682 | 0.8126 | 0.8278 | 0.5818 | 0.7862 | 0.7586 | 0.5412 | +0.0115 |
| e2 | v2c | 3 | yolov8s.pt | 800 | 100 | 0.8366 | 0.7881 | 0.8110 | 0.5855 +- 0.0128 | 0.7566 | 0.7206 | 0.5457 | +0.0152 |

Ghi chu: moi dong la trung binh tren cac seed co trong experiments.csv; cot cuoi la chenh lech mAP50-95 so voi baseline.
Chi gom cac thi nghiem danh gia tren cung tap test v2 (data_v2a / v2b / v2c co chung tap test 75 anh).
