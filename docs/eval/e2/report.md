# Phan tich loi - e2

- Weights: `weights/e2_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 800

## 1. Tong quan

- TP 68 / FP 29 / FN 20
- Precision **0.701** - Recall **0.773** - F1 **0.735**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.613, 0.815], R [0.647, 0.897], F1 [0.652, 0.823]
- So anh co it nhat 1 loi: 25/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 41 | 26 | 17 | 0.612 | 0.707 | 0.656 |
| no helmet | 27 | 3 | 3 | 0.900 | 0.900 | 0.900 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 5 | 17 | 13 | 0.227 | 0.278 | 0.250 |
| medium | 49 | 9 | 6 | 0.845 | 0.891 | 0.867 |
| large | 14 | 3 | 1 | 0.824 | 0.933 | 0.875 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:tiny`: 17
- `FP:possible_missing_label`: 15
- `FN:tiny`: 13
- `FP:edge`: 11
- `FP:low_conf`: 8
- `FN:crowded`: 8
- `FN:none`: 6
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

- Nguong cho F1 tot nhat: **0.55** (P 0.833 / R 0.739 / F1 0.783)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 8 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 4 | 1 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 2 | 1 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 3 | 0 |
| 150_jpg.rf.da56258e8812131fbb69ea79ce9f6e5e.jpg | 2 | 0 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 2 | 0 |
| 173_jpg.rf.26f4bffc7cce0f0ee1d27a2aa7844341.jpg | 1 | 1 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 1 | 1 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 0 | 2 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 2 | 0 |
| 7_jpg.rf.95878d4102b97531727b39ae141454c0.jpg | 2 | 0 |
| 937_jpg.rf.e8503e664dd4f5e7eb17c3396f869e12.jpg | 2 | 0 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 0 | 1 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 408_jpg.rf.2774e9e0a291e60d7e03ac47611c3c62.jpg | 1 | 0 |
| 570_jpg.rf.58e1e06fa5614e963b27677d944eabdf.jpg | 0 | 1 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 1 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
