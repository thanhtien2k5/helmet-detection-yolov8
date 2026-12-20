# Bao cao ra soat nhan

- Tong so co: **335** tren **248** anh.
- Co theo loai: edge 170, tiny 132, dup_box 33
- Co theo lop: no helmet 210, helmet 125

## Cach doc co

- `class_conflict`: hai box khac lop chong nhau > 50% -> gan nhu chac chan mot trong hai sai.
- `dup_box`: hai box cung lop trung nhau > 75% -> kha nang nhan trung.
- `edge`: box sat mep anh -> vat the bi cat, kho danh gia, de gay false positive.
- `tiny`: dien tich < 1% anh -> kho nhin, can xac nhan con la mu that khong.
- `aspect`: ty le w/h bat thuong (> 6) -> co the la box ve sai.

## File can xem

- `review_targets.csv`: danh sach anh uu tien (diem cao = nhieu co nang).
- `sheet_*.jpg`: contact sheet crop tung box theo loai co.
- `label_flags.csv`: chi tiet tung box.

## Quy trinh sua nhan

1. Mo `review_targets.csv`, xem anh goc trong dataset.
2. Ghi ket luan vao `docs/audit/corrections.csv` theo mau:

```
split,image,box_idx,action,new_class,x,y,w,h
test,169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg,1,set_class,0,,,,
test,145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg,,add,0,0.05,0.20,0.10,0.14
valid,xxx.jpg,2,delete,,,,,
```

3. Chay `python -m src.data.apply_corrections --corrections docs/audit/corrections.csv --dataset <dataset_v2>`.

Luu y: chi sua khi chac chan. Neu khong chac, ghi vao cot ghi chu trong bao cao thay vi sua.
