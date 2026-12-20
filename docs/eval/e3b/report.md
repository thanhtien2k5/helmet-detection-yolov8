# Phan tich loi - e3b

- Weights: `weights/e3b_150ep_s42.pt`
- Split: test (75 anh, 88 box GT)
- Nguong: conf 0.25, IoU 0.5, imgsz 800

## 1. Tong quan

- TP 73 / FP 38 / FN 15
- Precision **0.658** - Recall **0.830** - F1 **0.734**
- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [0.568, 0.760], R [0.708, 0.949], F1 [0.660, 0.813]
- So anh co it nhat 1 loi: 30/75

## 2. Theo lop

| lop | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| helmet | 46 | 31 | 12 | 0.597 | 0.793 | 0.681 |
| no helmet | 27 | 7 | 3 | 0.794 | 0.900 | 0.844 |

## 3. Theo kich thuoc

| nhom | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| small | 7 | 19 | 11 | 0.269 | 0.389 | 0.318 |
| medium | 51 | 15 | 4 | 0.773 | 0.927 | 0.843 |
| large | 15 | 4 | 0 | 0.789 | 1.000 | 0.882 |

## 4. Nguyen nhan loi (tag tu dong)

Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.

- `FP:tiny`: 19
- `FP:possible_missing_label`: 18
- `FP:edge`: 11
- `FN:tiny`: 11
- `FP:low_conf`: 7
- `FN:crowded`: 7
- `FN:none`: 3
- `FP:near_miss`: 3
- `FP:none`: 2
- `FN:edge`: 2

Y nghia:

- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).
- `FP:class_confusion` -> model nham helmet <-> no helmet.
- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).
- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.
- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.
- `FN:crowded` -> canh dong nguoi, de bo sot.

## 5. Chon nguong confidence

- Nguong cho F1 tot nhat: **0.55** (P 0.835 / R 0.750 / F1 0.790)
- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.

## 6. Anh loi nhieu nhat

| anh | FP | FN |
|---|---|---|
| 163_jpg.rf.0c741ddee39d9e1a714bd6c4c3f99738.jpg | 1 | 7 |
| 487_jpg.rf.14c7085aee7517425fd9807fdc732a37.jpg | 6 | 0 |
| 145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg | 2 | 1 |
| 155_jpg.rf.73af9808884d8ade2edcce8fb960281e.jpg | 3 | 0 |
| 42_jpg.rf.f7c3b699f1dcf6424e83319203487177.jpg | 2 | 1 |
| 60_jpg.rf.1aa20045dd066ede310e15935cee9517.jpg | 3 | 0 |
| 150_jpg.rf.da56258e8812131fbb69ea79ce9f6e5e.jpg | 2 | 0 |
| 184_jpg.rf.9238759862b2318ca2bcaab8e301a5b9.jpg | 2 | 0 |
| 5_jpg.rf.db44a1c7aa7a6e9bee79a4c3639ee100.jpg | 0 | 2 |
| 123_jpg.rf.5a154118003a885d57a06ae800bdf6ba.jpg | 1 | 0 |
| 166_jpg.rf.cc0b50ab88b39a55460012ad9c7d6b8e.jpg | 0 | 1 |
| 167_jpg.rf.386baa5f997bbde11847a5a07842f944.jpg | 1 | 0 |
| 169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg | 1 | 0 |
| 173_jpg.rf.26f4bffc7cce0f0ee1d27a2aa7844341.jpg | 1 | 0 |
| 176_jpg.rf.7b758edb14928b437d6fcb207791456f.jpg | 1 | 0 |
| 36_jpg.rf.ca9d1b5d396b462d73ee642c08958dbc.jpg | 0 | 1 |
| 38_jpg.rf.103a9cc124caf163519a6dddaddb95df.jpg | 1 | 0 |
| 408_jpg.rf.2774e9e0a291e60d7e03ac47611c3c62.jpg | 1 | 0 |
| 414_jpg.rf.d156a9639bc6d8ef8af1c2bd80075942.jpg | 1 | 0 |
| 43_jpg.rf.a1971d0bfff64d005e454d57d23a2aba.jpg | 0 | 1 |

Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`

![conf sweep](conf_sweep.png)
