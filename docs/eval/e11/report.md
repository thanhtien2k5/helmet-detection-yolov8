# Phan tich loi - e11

- Weights: `weights/e11_yolo11s_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 800

## 1. Tong quan

- TP 73 / FP 33 / FN 15
- Precision **0.689** - Recall **0.830** - F1 **0.753**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.600, 0.788], R [0.698, 0.957], F1 [0.677, 0.833]
- So anh co it nhat 1 loi: 28/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 46 | 28 | 12 | 0.622 | 0.793 | 0.697 |
| no helmet | 27 | 5 | 3 | 0.844 | 0.900 | 0.871 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 6 | 18 | 12 | 0.250 | 0.333 | 0.286 |
| medium | 52 | 10 | 3 | 0.839 | 0.945 | 0.889 |
| large | 15 | 5 | 0 | 0.750 | 1.000 | 0.857 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:tiny`: 18
- `FP:possible_missing_label`: 16
- `FN:tiny`: 12
- `FP:edge`: 9
- `FN:crowded`: 7
- `FP:none`: 5
- `FP:low_conf`: 4
- `FN:edge`: 2
- `FN:none`: 2
- `FP:near_miss`: 1

Y nghia:

- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).
- `FP:class_confusion` -> model nham helmet <-> no helmet.
- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).
- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.
- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.
- `FN:crowded` -> canh dong nguoi, de bo sot.

## 5. Chon nguong confidence

- Nguong cho F1 tot nhat: **0.60** (P 0.827 / R 0.761 / F1 0.793)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 7 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 4 | 0 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 4 | 0 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 4 | 0 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 2 | 0 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 1 | 1 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 0 | 2 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 1 | 0 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 1 | 0 |
| 150_jpg.rf.da56258e8812131fbb69ea79ce9f6e5e.jpg | 1 | 0 |
| 153_jpg.rf.c7d27db4d03b6c749179148536ede2f6.jpg | 1 | 0 |
| 161_jpg.rf.3d15613269956eac33cd863226a8aedb.jpg | 1 | 0 |
| 166_jpg.rf.cc0b50ab88b39a55460012ad9c7d6b8e.jpg | 0 | 1 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 173_jpg.rf.26f4bffc7cce0f0ee1d27a2aa7844341.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 38_jpg.rf.103a9cc124caf163519a6dddaddb95df.jpg | 1 | 0 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
