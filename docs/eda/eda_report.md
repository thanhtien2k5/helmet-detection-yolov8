# Bao cao khao sat du lieu (EDA)

## 1. Quy mo

- Tong so anh: **800** (train 566 / valid 117 / test 117)
- Tong so box: **899** (helmet 381 / no helmet 518)
- Anh khong co nhan (background): train 103, valid 29, test 21
- Trung binh box/anh: 1.12

## 2. Mat can bang lop

- Ty le box helmet : no helmet = **381 : 518** (42.4% la helmet)
- Lop helmet it box hon va kho hon (theo ket qua baseline), can luu y khi chon augmentation va nguong confidence.

## 3. Kich thuoc vat the

- Trung vi dien tich box helmet: **3.40%** dien tich anh
- Ty le box helmet co dien tich < 1%: **24.7%**
- Ty le toan bo box < 1%: **14.7%** -> bai toan vat the nho, can imgsz lon hon 640.

## 4. Do phan giai anh

- Width: min 185 / median 635 / max 4256
- Height: min 183 / median 600 / max 2832
- Anh trai rong tu 360x240 den 1920x1280; resize ve 640 lam mat chi tiet cua mu nho.

## 5. Nhan xet so bo

1. Dataset nho (duoi 1000 anh) nen moi thay doi ve chat luong nhan co tac dong lon hon viec doi kien truc.
2. Nhieu anh khong nhan (background) giup giam false positive, nen giu lai.
3. Can kiem tra trung lap giua cac split (xem `docs/audit/duplicates.csv`).
4. Can ra soat nhan cac box nho va box o mep anh (xem `docs/audit/label_flags.csv`).

## 6. Bieu do

![class balance](class_balance.png)

![box area](box_area.png)

![resolutions](resolutions.png)

![boxes per image](boxes_per_image.png)

![samples](samples_gt.jpg)
