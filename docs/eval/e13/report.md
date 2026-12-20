# Phan tich loi - e13

- Weights: `weights/e13_nogeo_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 800

## 1. Tong quan

- TP 68 / FP 25 / FN 20
- Precision **0.731** - Recall **0.773** - F1 **0.751**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.632, 0.836], R [0.633, 0.910], F1 [0.663, 0.844]
- So anh co it nhat 1 loi: 24/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 42 | 23 | 16 | 0.646 | 0.724 | 0.683 |
| no helmet | 26 | 2 | 4 | 0.929 | 0.867 | 0.897 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 4 | 13 | 14 | 0.235 | 0.222 | 0.229 |
| medium | 49 | 10 | 6 | 0.831 | 0.891 | 0.860 |
| large | 15 | 2 | 0 | 0.882 | 1.000 | 0.938 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:possible_missing_label`: 19
- `FN:tiny`: 14
- `FP:tiny`: 13
- `FP:edge`: 8
- `FN:crowded`: 8
- `FN:none`: 5
- `FN:edge`: 2
- `FP:low_conf`: 2
- `FP:near_miss`: 1

Y nghia:

- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).
- `FP:class_confusion` -> model nham helmet <-> no helmet.
- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).
- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.
- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.
- `FN:crowded` -> canh dong nguoi, de bo sot.

## 5. Chon nguong confidence

- Nguong cho F1 tot nhat: **0.25** (P 0.731 / R 0.773 / F1 0.751)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 8 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 5 | 1 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 3 | 0 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 1 | 1 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 0 | 2 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 2 | 0 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 0 | 2 |
| 824_jpg.rf.8f8d22fc1c88eaad3ca0b5b17b8cf4c7.jpg | 2 | 0 |
| 150_jpg.rf.da56258e8812131fbb69ea79ce9f6e5e.jpg | 1 | 0 |
| 166_jpg.rf.cc0b50ab88b39a55460012ad9c7d6b8e.jpg | 0 | 1 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 1 | 0 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 173_jpg.rf.26f4bffc7cce0f0ee1d27a2aa7844341.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 408_jpg.rf.2774e9e0a291e60d7e03ac47611c3c62.jpg | 1 | 0 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 0 | 1 |
| 7_jpg.rf.95878d4102b97531727b39ae141454c0.jpg | 1 | 0 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
