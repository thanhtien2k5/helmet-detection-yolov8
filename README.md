# Phát hiện mũ bảo hiểm bằng YOLOv8 — từ baseline đến cải tiến có kiểm chứng

Đề tài môn Lập trình trí tuệ nhân tạo, Khoa CNTT, Trường Đại học Quy Nhơn.
Bài toán: phát hiện người đi xe có đội mũ bảo hiểm (`helmet`) hay không (`no helmet`) trong ảnh và video giao thông.

![Kết quả mô hình cải tiến trên ảnh kiểm tra](docs/report/figures/fig_intro.jpg)

## Điểm chính

- **Quy trình có đối chứng:** 16 lần huấn luyện, mỗi thí nghiệm chỉ đổi một yếu tố, cùng tập kiểm tra, nhiều seed, kiểm định bootstrap.
- **Kết quả (mAP50-95, tập kiểm tra 75 ảnh, trung bình 3 seed):** baseline `0,570 ± 0,009` → cấu hình cuối `0,604 ± 0,020`.
- **Kết luận trung thực:** phần lớn mức tăng đến từ TTA (suy luận kèm lật ảnh và đa tỉ lệ). Khi baseline cũng dùng TTA, chênh lệch chỉ còn `+0,004`, khoảng tin cậy 95% `[−0,016; +0,025]`, tức chưa có ý nghĩa thống kê. Các giả thuyết không được ủng hộ (bỏ chân dung, đóng băng backbone, tăng cường mạnh, YOLO11s…) được giữ lại như kết quả âm.
- **Đã sửa lỗi dữ liệu:** phát hiện 287/800 ảnh ngoài miền giao thông, 7 nhóm ảnh trùng lặp, nhãn sai và khung trùng; mọi thay đổi ghi trong `docs/audit/`.
- **Triển khai:** đo độ bền với 9 kiểu ảnh xấu, chọn ngưỡng tin cậy, tốc độ (32 FPS trên RTX 3060 Laptop với 800 px + TTA), giao diện web và webcam.

| Cấu hình | mAP50-95 |
|---|---|
| E0: baseline (dữ liệu v2a, 640 px) | 0,570 ± 0,009 |
| E2: dữ liệu làm sạch, huấn luyện 800 px | 0,586 ± 0,016 |
| **E2 + suy luận 800 px + TTA (cấu hình cuối)** | **0,604 ± 0,020** |

Báo cáo đầy đủ: [`docs/report/BAO_CAO_TIEU_LUAN.pdf`](docs/report/BAO_CAO_TIEU_LUAN.pdf) · Slide: [`docs/report/SLIDE_CAI_TIEN_MO_HINH.pptx`](docs/report/SLIDE_CAI_TIEN_MO_HINH.pptx)

## Chạy thử nhanh (không cần dữ liệu huấn luyện)

Repo đã kèm hai trọng số cuối cùng trong `weights/`.

```bash
pip install -r requirements.txt          # đã gồm gradio cho giao diện web

python -m src.demo.predict --source data/samples            # ảnh hoặc thư mục ảnh; kết quả trong outputs/predict
python app.py                                          # giao diện web so sánh E0 và E2: http://127.0.0.1:7861
python -m src.demo.realtime --compare                       # webcam, ghép cạnh hai mô hình (phím q để thoát)
```

Tùy chọn hữu ích: `--no-tta` (nhanh gấp đôi), `--conf 0.06` (chế độ cảnh báo, ít bỏ sót người không đội mũ).
Máy không có GPU vẫn chạy được, tốc độ khoảng 4–13 khung hình/giây.

## Cấu trúc thư mục

```
├── app.py                 giao diện web Gradio: so sánh E0 và E2 trên ảnh và webcam
├── src/                   mã nguồn, chạy bằng `python -m src.<gói>.<tên>`
│   ├── core/              tiện ích dùng chung: common (đường dẫn, đọc nhãn), geom (hình học), viz (vẽ)
│   ├── data/              chuẩn bị và rà soát dữ liệu: prepare_data, eda, dedup,
│   │                      audit_labels, audit_domain, apply_corrections
│   ├── modeling/          huấn luyện và đánh giá: train, evaluate, analyze (phân tích lỗi),
│   │                      sweep_infer (quét suy luận), report_tables
│   ├── validation/        kiểm định kết quả: bootstrap_ci, robustness (độ bền),
│   │                      speed_bench (tốc độ), deploy_threshold (chọn ngưỡng)
│   └── demo/              predict (ảnh, thư mục, video), realtime (webcam)
├── configs/exp/           mỗi thí nghiệm một file yaml (e0, e2, e3, e7, e8, e10…)
├── scripts/               tạo data yaml, notebook Colab, hình cho báo cáo
├── notebooks/             notebook Colab; runs/ là các lần chạy đầy đủ còn output
├── weights/               e0_s42.pt (baseline), e2_s42.pt (cải tiến)
├── results/               experiments.csv và số đo từng lần chạy
├── data/                  samples/ (ảnh minh họa); dữ liệu tải riêng, xem data/README.md
└── docs/
    ├── report/            báo cáo, slide, hình (figures/)
    ├── results/           bảng tổng hợp, bootstrap, độ bền, tốc độ, nhật ký các ngày
    ├── eval/              phân tích lỗi từng cấu hình
    ├── audit/, eda/       rà soát và khảo sát dữ liệu
    └── PLAN.md, IMPROVEMENT_PLAN.md, DATA_FINDINGS.md, COLAB_GUIDE.md
```

## Tái lập toàn bộ thí nghiệm

1. Tải dữ liệu và dựng các tập v2a, v2b, v2c theo [`data/README.md`](data/README.md).
2. Huấn luyện một thí nghiệm, ví dụ baseline và cấu hình cải tiến:

```bash
python -m src.modeling.train --exp e0 --data configs/data_v2a_resolved.yaml
python -m src.modeling.train --exp e2 --data configs/data_v2c_resolved.yaml
python -m src.modeling.analyze --weights weights/e2_s42.pt --tag e2 --imgsz 800
python -m src.modeling.report_tables
```

Các lệnh trong tài liệu và notebook đã theo cấu trúc gói con. Riêng nhật ký cũ (`docs/results/day*_findings.md`, `notebooks/runs/`, `Helmet_Colab_ngay5_bo_sung.ipynb`) ghi lại thời điểm mã còn nằm phẳng trong `src/` (ví dụ `src.train` nay là `src.modeling.train`).

Huấn luyện trên Google Colab (Tesla T4): xem [`docs/COLAB_GUIDE.md`](docs/COLAB_GUIDE.md) và `notebooks/`.
Mỗi thí nghiệm là một file trong `configs/exp/`; bảng đối chiếu mọi lần chạy nằm ở `results/experiments.csv`.

## Ma trận thí nghiệm (tóm tắt)

| ID | Thay đổi so với nền | Kết luận |
|---|---|---|
| E0 | baseline YOLOv8s, dữ liệu v2a, 640 px | mốc so sánh |
| E2 | huấn luyện ở 800 px (dữ liệu v2c) | +0,016, chưa vượt nhiễu khi so công bằng |
| E2 + TTA | suy luận 800 px kèm TTA | TTA tăng điểm ở cả 6 cấu hình đã thử (trung bình +0,029) |
| E3 | tăng cường dữ liệu mạnh | −0,018 (3 seed), không giúp |
| E7 | bỏ ảnh chân dung khỏi train | −0,064 |
| E10 | đóng băng 10 lớp backbone | −0,044 |
| E11 | YOLO11s thay YOLOv8s | −0,019 |
| E12, E13 | tách riêng tăng cường hình học | không ủng hộ giả thuyết "xoay làm lỏng khung" |

Chi tiết và số đo gốc: `docs/results/summary_table.md`, `docs/results/day5_findings.md`.
Các nhật ký `day1`–`day3` ghi lại quá trình và có thể chứa nhận định đã được `day5` sửa lại.

## Hạn chế

Tập kiểm tra chỉ 75 ảnh (88 khung) nên khoảng tin cậy của từng mô hình rộng khoảng ±0,10; chỉ ảnh tĩnh ban ngày từ một nguồn;
chưa thử trên camera giao thông thật. Chưa nên dùng để xử phạt tự động.

## Ghi nhận và giấy phép

- Dữ liệu: Roboflow Universe, `helmet-no-helmet-detection-y1g4q` v3 (MIT). Ảnh mẫu giao thông từ Pexels.
- Mô hình và thư viện: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Bố cục giao diện web lấy cảm hứng từ Horizon UI (MIT).
- Mã nguồn của nhóm phát hành theo giấy phép MIT (xem `LICENSE`).
