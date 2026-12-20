# Phan tich loi - e3

- Weights: `weights/e3_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 800

## 1. Tong quan

- TP 74 / FP 25 / FN 14
- Precision **0.747** - Recall **0.841** - F1 **0.791**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.643, 0.857], R [0.721, 0.961], F1 [0.715, 0.879]
- So anh co it nhat 1 loi: 20/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 46 | 23 | 12 | 0.667 | 0.793 | 0.724 |
| no helmet | 28 | 2 | 2 | 0.933 | 0.933 | 0.933 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 7 | 13 | 11 | 0.350 | 0.389 | 0.368 |
| medium | 52 | 11 | 3 | 0.825 | 0.945 | 0.881 |
| large | 15 | 1 | 0 | 0.938 | 1.000 | 0.968 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:possible_missing_label`: 16
- `FP:tiny`: 13
- `FN:tiny`: 11
- `FN:crowded`: 7
- `FP:edge`: 5
- `FN:none`: 2
- `FN:edge`: 2
- `FP:none`: 1
- `FP:near_miss`: 1
- `FP:low_conf`: 1

Y nghia:

- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).
- `FP:class_confusion` -> model nham helmet <-> no helmet.
- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).
- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.
- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.
- `FN:crowded` -> canh dong nguoi, de bo sot.

## 5. Chon nguong confidence

- Nguong cho F1 tot nhat: **0.30** (P 0.755 / R 0.841 / F1 0.796)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 7 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 5 | 0 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 5 | 0 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 2 | 1 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 1 | 1 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 1 | 0 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 1 | 0 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 1 | 0 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 0 | 1 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 0 | 1 |
| 7_jpg.rf.95878d4102b97531727b39ae141454c0.jpg | 1 | 0 |
| 814_jpg.rf.bbed011bd212be02a722e19f9462d095.jpg | 1 | 0 |
| 824_jpg.rf.8f8d22fc1c88eaad3ca0b5b17b8cf4c7.jpg | 1 | 0 |
| 931_jpg.rf.cdae11ed2d41c513bcc90a6e9d8b20ca.jpg | 1 | 0 |
| 937_jpg.rf.e8503e664dd4f5e7eb17c3396f869e12.jpg | 1 | 0 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
