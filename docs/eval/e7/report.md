# Phan tich loi - e7

- Weights: `weights/e7_data_v2b_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 640

## 1. Tong quan

- TP 70 / FP 31 / FN 18
- Precision **0.693** - Recall **0.795** - F1 **0.741**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.606, 0.784], R [0.670, 0.925], F1 [0.654, 0.821]
- So anh co it nhat 1 loi: 27/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 43 | 26 | 15 | 0.623 | 0.741 | 0.677 |
| no helmet | 27 | 5 | 3 | 0.844 | 0.900 | 0.871 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 4 | 14 | 14 | 0.222 | 0.222 | 0.222 |
| medium | 52 | 12 | 3 | 0.812 | 0.945 | 0.874 |
| large | 14 | 5 | 1 | 0.737 | 0.933 | 0.824 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:tiny`: 14
- `FN:tiny`: 14
- `FP:possible_missing_label`: 13
- `FP:edge`: 12
- `FP:low_conf`: 8
- `FN:crowded`: 7
- `FN:none`: 4
- `FP:none`: 3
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

- Nguong cho F1 tot nhat: **0.45** (P 0.819 / R 0.773 / F1 0.795)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 7 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 4 | 1 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 1 | 2 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 1 | 2 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 2 | 0 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 2 | 0 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 1 | 1 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 2 | 0 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 0 | 2 |
| 7_jpg.rf.95878d4102b97531727b39ae141454c0.jpg | 2 | 0 |
| 937_jpg.rf.e8503e664dd4f5e7eb17c3396f869e12.jpg | 1 | 1 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 1 | 0 |
| 126_jpg.rf.694d4fbf4918ab6c9129bbdebb145419.jpg | 0 | 1 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 1 | 0 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 1 | 0 |
| 38_jpg.rf.103a9cc124caf163519a6dddaddb95df.jpg | 1 | 0 |
| 408_jpg.rf.2774e9e0a291e60d7e03ac47611c3c62.jpg | 1 | 0 |
| 534_jpg.rf.db916f8e50fa224ad483567a213f9983.jpg | 1 | 0 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
