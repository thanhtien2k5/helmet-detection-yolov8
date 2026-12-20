# Phan tich loi - e8

- Weights: `weights/e8_data_v2c_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 640

## 1. Tong quan

- TP 70 / FP 38 / FN 18
- Precision **0.648** - Recall **0.795** - F1 **0.714**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.557, 0.747], R [0.692, 0.912], F1 [0.643, 0.792]
- So anh co it nhat 1 loi: 29/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 46 | 33 | 12 | 0.582 | 0.793 | 0.672 |
| no helmet | 24 | 5 | 6 | 0.828 | 0.800 | 0.814 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 8 | 22 | 10 | 0.267 | 0.444 | 0.333 |
| medium | 47 | 11 | 8 | 0.810 | 0.855 | 0.832 |
| large | 15 | 5 | 0 | 0.750 | 1.000 | 0.857 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:possible_missing_label`: 24
- `FP:tiny`: 22
- `FP:edge`: 12
- `FN:tiny`: 10
- `FN:none`: 7
- `FN:crowded`: 6
- `FP:low_conf`: 5
- `FN:edge`: 2
- `FP:near_miss`: 1

Y nghia:

- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).
- `FP:class_confusion` -> model nham helmet <-> no helmet.
- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).
- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.
- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.
- `FN:crowded` -> canh dong nguoi, de bo sot.

## 5. Chon nguong confidence

- Nguong cho F1 tot nhat: **0.60** (P 0.821 / R 0.727 / F1 0.771)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 6 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 4 | 1 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 4 | 0 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 2 | 1 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 2 | 1 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 1 | 2 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 0 | 2 |
| 150_jpg.rf.da56258e8812131fbb69ea79ce9f6e5e.jpg | 2 | 0 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 2 | 0 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 2 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 2 | 0 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 2 | 0 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 931_jpg.rf.cdae11ed2d41c513bcc90a6e9d8b20ca.jpg | 2 | 0 |
| 153_jpg.rf.c7d27db4d03b6c749179148536ede2f6.jpg | 1 | 0 |
| 166_jpg.rf.cc0b50ab88b39a55460012ad9c7d6b8e.jpg | 0 | 1 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 408_jpg.rf.2774e9e0a291e60d7e03ac47611c3c62.jpg | 1 | 0 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
