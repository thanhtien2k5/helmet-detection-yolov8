# Phan tich loi - e0

- Weights: `weights/e0_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 640

## 1. Tong quan

- TP 69 / FP 27 / FN 19
- Precision **0.719** - Recall **0.784** - F1 **0.750**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.618, 0.824], R [0.667, 0.913], F1 [0.670, 0.839]
- So anh co it nhat 1 loi: 24/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 44 | 24 | 14 | 0.647 | 0.759 | 0.698 |
| no helmet | 25 | 3 | 5 | 0.893 | 0.833 | 0.862 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 5 | 18 | 13 | 0.217 | 0.278 | 0.244 |
| medium | 49 | 8 | 6 | 0.860 | 0.891 | 0.875 |
| large | 15 | 1 | 0 | 0.938 | 1.000 | 0.968 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:tiny`: 18
- `FP:possible_missing_label`: 14
- `FN:tiny`: 13
- `FP:edge`: 9
- `FN:crowded`: 7
- `FP:low_conf`: 6
- `FN:none`: 5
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

- Nguong cho F1 tot nhat: **0.50** (P 0.808 / R 0.716 / F1 0.759)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 7 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 5 | 1 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 3 | 0 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 2 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 2 | 0 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 2 | 0 |
| 78_jpg.rf.0eab848cb5dd3556df1fa357db027dd4.jpg | 0 | 2 |
| 822_jpg.rf.a87d1a0b357c4af59dd11949efe78aa3.jpg | 2 | 0 |
| 824_jpg.rf.8f8d22fc1c88eaad3ca0b5b17b8cf4c7.jpg | 2 | 0 |
| 92_jpg.rf.7c323fd37dacea34f586c697ab2ed25d.jpg | 0 | 2 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 0 | 1 |
| 126_jpg.rf.694d4fbf4918ab6c9129bbdebb145419.jpg | 1 | 0 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 1 | 0 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 173_jpg.rf.26f4bffc7cce0f0ee1d27a2aa7844341.jpg | 1 | 0 |
| 177_jpg.rf.c26346e4380d5d0d5db6dd1b14fc7e8f.jpg | 0 | 1 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 0 | 1 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 0 | 1 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
