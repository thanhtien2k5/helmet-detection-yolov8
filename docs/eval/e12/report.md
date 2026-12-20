# Phan tich loi - e12

- Weights: `weights/e12_geo_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 800

## 1. Tong quan

- TP 70 / FP 30 / FN 18
- Precision **0.700** - Recall **0.795** - F1 **0.745**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.603, 0.806], R [0.680, 0.921], F1 [0.663, 0.837]
- So anh co it nhat 1 loi: 24/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 44 | 27 | 14 | 0.620 | 0.759 | 0.682 |
| no helmet | 26 | 3 | 4 | 0.897 | 0.867 | 0.881 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 6 | 17 | 12 | 0.261 | 0.333 | 0.293 |
| medium | 49 | 11 | 6 | 0.817 | 0.891 | 0.852 |
| large | 15 | 2 | 0 | 0.882 | 1.000 | 0.938 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:tiny`: 17
- `FP:possible_missing_label`: 15
- `FN:tiny`: 12
- `FP:edge`: 10
- `FN:crowded`: 7
- `FP:low_conf`: 6
- `FN:none`: 5
- `FP:near_miss`: 3
- `FN:edge`: 2

Y nghia:

- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).
- `FP:class_confusion` -> model nham helmet <-> no helmet.
- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).
- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.
- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.
- `FN:crowded` -> canh dong nguoi, de bo sot.

## 5. Chon nguong confidence

- Nguong cho F1 tot nhat: **0.65** (P 0.851 / R 0.716 / F1 0.778)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 3 | 7 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 5 | 0 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 3 | 1 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 2 | 1 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 2 | 1 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 0 | 2 |
| 7_jpg.rf.95878d4102b97531727b39ae141454c0.jpg | 2 | 0 |
| 822_jpg.rf.a87d1a0b357c4af59dd11949efe78aa3.jpg | 2 | 0 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 0 | 1 |
| 126_jpg.rf.694d4fbf4918ab6c9129bbdebb145419.jpg | 1 | 0 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 1 | 0 |
| 166_jpg.rf.cc0b50ab88b39a55460012ad9c7d6b8e.jpg | 0 | 1 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 1 | 0 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 173_jpg.rf.26f4bffc7cce0f0ee1d27a2aa7844341.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 408_jpg.rf.2774e9e0a291e60d7e03ac47611c3c62.jpg | 1 | 0 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
