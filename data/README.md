# Dữ liệu

Thư mục này không chứa dataset (không đưa lên git). Chỉ có `samples/` (ảnh minh họa cho demo).

Bộ dữ liệu gốc: Roboflow Universe, dự án `helmet-no-helmet-detection-y1g4q`, phiên bản 3, giấy phép MIT,
2 lớp: `0 = helmet`, `1 = no helmet`; 800 ảnh (566 train / 117 valid / 117 test).

Cách dựng lại (đặt dataset đã tải về vào `data/raw/helmet_dataset_clean/`, cấu trúc `train|valid|test/{images,labels}`):

```bash
python -m src.data.prepare_data --out configs/data_v1_resolved.yaml
python -m src.data.dedup --threshold 4 --pixel-tol 12
python -m src.data.prepare_data --build-v2 data/processed/helmet_dataset_v2a --drop-csv docs/audit/drop_list.csv --drop-csv-test docs/audit/portrait_images.csv --out configs/data_v2a_resolved.yaml
python -m src.data.prepare_data --build-v2 data/processed/helmet_dataset_v2b --drop-csv docs/audit/drop_list.csv --drop-csv-test docs/audit/portrait_images.csv --out configs/data_v2b_resolved.yaml
python -m src.data.apply_corrections --corrections docs/audit/corrections.csv --dataset data/processed/helmet_dataset_v2a
python -m src.data.apply_corrections --corrections docs/audit/corrections.csv --dataset data/processed/helmet_dataset_v2b
python scripts/make_data_configs.py
```

Danh sách ảnh bị loại, nhãn đã sửa và lý do nằm trong `docs/audit/`.
Ảnh `giao_thong_pexels_30726385.jpg` lấy từ Pexels (giấy phép miễn phí của Pexels).
