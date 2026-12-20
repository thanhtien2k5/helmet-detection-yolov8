# Phan tich loi - e10

- Weights: `weights/e10_freeze_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 800

## 1. Tong quan

- TP 68 / FP 21 / FN 20
- Precision **0.764** - Recall **0.773** - F1 **0.768**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.686, 0.855], R [0.617, 0.927], F1 [0.679, 0.854]
- So anh co it nhat 1 loi: 24/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 41 | 18 | 17 | 0.695 | 0.707 | 0.701 |
| no helmet | 27 | 3 | 3 | 0.900 | 0.900 | 0.900 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 4 | 9 | 14 | 0.308 | 0.222 | 0.258 |
| medium | 49 | 10 | 6 | 0.831 | 0.891 | 0.860 |
| large | 15 | 2 | 0 | 0.882 | 1.000 | 0.938 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:possible_missing_label`: 17
- `FN:tiny`: 14
- `FP:tiny`: 9
- `FN:crowded`: 9
- `FP:edge`: 6
- `FN:none`: 4
- `FN:edge`: 2
- `FP:none`: 1
- `FP:low_conf`: 1

Y nghia:

- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).
- `FP:class_confusion` -> model nham helmet <-> no helmet.
- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).
- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.
- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.
- `FN:crowded` -> canh dong nguoi, de bo sot.

## 5. Chon nguong confidence

- Nguong cho F1 tot nhat: **0.65** (P 0.840 / R 0.716 / F1 0.773)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 0 | 9 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 2 | 1 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 2 | 0 |
| 150_jpg.rf.da56258e8812131fbb69ea79ce9f6e5e.jpg | 2 | 0 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 2 | 0 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 1 | 1 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 0 | 2 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 0 | 2 |
| 166_jpg.rf.cc0b50ab88b39a55460012ad9c7d6b8e.jpg | 0 | 1 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 173_jpg.rf.26f4bffc7cce0f0ee1d27a2aa7844341.jpg | 0 | 1 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 408_jpg.rf.2774e9e0a291e60d7e03ac47611c3c62.jpg | 1 | 0 |
| 459_jpg.rf.e9e9acbe56aa247cfa3373f37b875bed.jpg | 1 | 0 |
| 756_jpg.rf.76274a5b266d12e17599c9bfb282f598.jpg | 1 | 0 |
| 7_jpg.rf.95878d4102b97531727b39ae141454c0.jpg | 1 | 0 |
| 814_jpg.rf.bbed011bd212be02a722e19f9462d095.jpg | 1 | 0 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
