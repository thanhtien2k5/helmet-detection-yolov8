# Hướng dẫn chạy trên Colab (dành cho người chạy code)

## 1. Chuẩn bị (làm 1 lần)

1. Chạy `python scripts/make_bundle.py` rồi tải file `dist/helmet_colab.zip` lên Google Drive
   (để ở `MyDrive/LTTTNT/helmet_colab.zip`, ghi đè bản cũ).
   Mọi thứ của dự án trên Drive nằm trong `MyDrive/LTTTNT/`: zip, `helmet_backup/` (kết quả), `helmet_new_images/` (ảnh demo).
   Lần đầu chạy, notebook tự copy backup cũ `MyDrive/helmet_backup` sang `MyDrive/LTTTNT/helmet_backup`.
2. Mở Google Colab → **File → Upload notebook** → chọn `notebooks/Helmet_Colab.ipynb`.
3. **Runtime → Change runtime type → T4 GPU**.

File zip đã gồm: mã nguồn `src/`, `scripts/`, `configs/`, `docs/` (báo cáo EDA, audit nhãn),
thư mục `data/` với 3 phiên bản dữ liệu (`data/raw/helmet_dataset_clean` = v1, `data/processed/helmet_dataset_v2a`, `data/processed/helmet_dataset_v2b`)
và **`results/experiments.csv`** (hiện có 3 dòng E0 seed 42, 0, 1).

## 2. Các phần trong notebook

| Phần | Nội dung | Ghi chú |
|---|---|---|
| 1 | Mount Drive, giải nén, khôi phục kết quả cũ | chạy mỗi phiên; tự gộp `experiments.csv` giữa zip và backup Drive |
| 2 | Cài `ultralytics`, kiểm tra GPU | chạy lại sau khi runtime restart |
| 3 | Tạo `data_*_resolved.yaml` theo đường dẫn Colab | chạy lại sau khi runtime restart |
| 4 | **Train** (`src.modeling.train`) rồi **Backup** | sửa `EXP`, `DATA`, `SEED`; Backup in ra số dòng CSV, danh sách runs/weights |
| 5 | **Phân tích lỗi** (`src.modeling.analyze`) rồi **Backup** | sửa `TAG`, `WEIGHTS`, `IMGSZ` |
| 5b | **Quét cấu hình suy luận** (`src.modeling.sweep_infer`: imgsz lúc test × TTA) rồi **Backup** | sửa `TAG`, `WEIGHTS`, `IMGSZ_LIST`; chọn theo cột `val` trong `sweep.md` |
| 6 | Chạy thêm seed 0, 1 cho cấu hình tốt nhất | E0 đã đủ 3 seed; mở dòng cho cấu hình thắng cuộc |
| 7 | Bảng so sánh (`src.modeling.report_tables`) | xem `docs/results/summary_table.md` |
| 8 | Demo dự đoán dữ liệu mới (`src.demo.predict`) | upload ảnh vào `MyDrive/LTTTNT/helmet_new_images` |
| 9 | Backup lần cuối + in `experiments.csv` | |

**Quan trọng:** sau mỗi lần train/analyze, chạy ô **Backup** và nhìn thấy dòng
`experiments.csv: N dòng` + tên run trong `runs:` trước khi tắt Colab. Đợt trước
backup trên Drive chỉ có E0 seed 42 (thiếu seed 0, 1); số liệu seed 0, 1 đã được khôi phục
từ output notebook vào `results/experiments.csv` trong zip mới.

## 3. Trạng thái và thứ tự chạy tiếp

Đã xong: **E0** (YOLOv8s, 640, 100 epoch, data v2a) — 3 seed: mAP50-95 **0.5707 ± 0.0064**.
Chiến lược cải tiến đầy đủ: `docs/IMPROVEMENT_PLAN.md`. Thứ tự chạy tiếp:

| Thứ tự | EXP | DATA | Thời gian ước tính (T4) | Lý do |
|---|---|---|---|---|
| 1 | `e2` | `configs/data_v2a_resolved.yaml` | ~45–60 phút | vật thể nhỏ đang yếu nhất (small P 0.217 / R 0.278); imgsz 800 |
| 2 | `e3` | `configs/data_v2a_resolved.yaml` | ~45–60 phút | aug tuned chống overfit (train loss 0.39 vs val 0.83) |
| 3 | `e7_data_v2b` | `configs/data_v2b_resolved.yaml` | ~12–18 phút | bỏ 209 chân dung khỏi train + 36 khỏi valid; cân bằng lớp giống test |
| 4 | `e8_data_v2c` | `configs/data_v2c_resolved.yaml` | ~15–20 phút | chỉ đổi valid sang sạch (yaml v2c do Phần 3 tự sinh): tách hiệu ứng chọn checkpoint |
| 5 | seed 0, 1 cho cấu hình thắng | như cấu hình đó | ~2× thời gian 1 lần chạy | báo mean ± std |
| 6 | `src.modeling.sweep_infer` (E6) | `--data data_v2a`, `--val-data data_v2c` | ~5–10 phút | chọn imgsz lúc test + TTA trên valid sạch |
| 7 | `e1`, `e4`, `e5` (chỉ nếu còn thời gian) | `configs/data_v2a_resolved.yaml` | 25–90 phút | E1 đã hạ ưu tiên vì val bão hòa từ epoch ~70 |

Không sửa nhãn test trong giai đoạn cải tiến. `src.modeling.sweep_infer` không ghi vào
`experiments.csv` (chỉ là cấu hình suy luận, lưu ở `docs/eval/<tag>/sweep.md`).

## 4. Khi chạy phân tích lỗi (Phần 5)

- `TAG` tự đặt, ví dụ `e2`, `e3`, `e7_data_v2b`, `e8_data_v2c`.
- `WEIGHTS`: `weights/e2_s42.pt`, `weights/e3_s42.pt`, `weights/e7_data_v2b_s42.pt`, `weights/e8_data_v2c_s42.pt`.
- `IMGSZ`: 640 cho e0/e1/e7/e8, 800 cho e2/e3/e5, 960 cho e4.
- Ô này dùng `--data data/processed/helmet_dataset_v2a`, đúng 75 ảnh test v2 (giống lúc train).

## 5. Sau mỗi phiên, gửi lại cho tôi

- `results/experiments.csv` (hoặc nội dung bảng in ra ở Phần 9)
- `docs/eval/<tag>/report.md` và `conf_sweep.png` của cấu hình vừa chạy
- `docs/results/summary_table.md` và `docs/eval/<tag>/sweep.md` (khi đã chạy Phần 5b)

## 6. Xử lý sự cố

- **CUDA out of memory**: thêm `--override batch=4` khi chạy `src.modeling.train` (hoặc sửa `batch`
  trong `configs/exp/<id>.yaml`), không đổi `imgsz`.
- **Colab ngắt giữa chừng**: mở lại runtime, chạy Phần 1 → 2 → 3 (backup tự khôi phục),
  rồi train lại thí nghiệm đang dở từ đầu.
- **Không thấy file zip**: kiểm tra biến `ZIP` ở Phần 1.
- **Ultralytics báo lỗi tham số**: chạy `pip show ultralytics`, gửi lại phiên bản cho tôi.
- **Hết VRAM ở e2/e3/e4/e5**: giảm batch tương ứng (10 → 8, 8 → 6, 6 → 4).
- **Không thấy file kết quả trong backup**: chờ Drive đồng bộ vài giây; chạy lại ô Backup.
