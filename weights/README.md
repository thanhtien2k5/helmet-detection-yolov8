# Trọng số

| File | Mô hình | Cách dùng |
|---|---|---|
| `e0_s42.pt` | Baseline E0: YOLOv8s, dữ liệu v2a, huấn luyện 640 px, 100 epoch, seed 42 | suy luận 640 px, không TTA |
| `e2_s42.pt` | Cải tiến E2: dữ liệu v2c, huấn luyện 800 px, seed 42 | suy luận 800 px, có TTA (cấu hình cuối) |

Các trọng số thí nghiệm khác (E3, E7, E8, E10, E11, các seed 0/1) không đưa lên repo vì dung lượng;
số liệu của chúng nằm trong `results/experiments.csv` và `docs/eval/`.
Trọng số tiền huấn luyện COCO `yolov8s.pt` được Ultralytics tự tải khi huấn luyện.
