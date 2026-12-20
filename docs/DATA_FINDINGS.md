# Phat hien ve du lieu va cach lam sach (v1 -> v2)

Tai lieu nay tom tat cac phat hien khi khao sat `helmet_dataset_clean` (v1) va
nhung thay doi da ap dung de tao `helmet_dataset_v2a` / `helmet_dataset_v2b`.
Moi con so deu co the tai tao bang cac script trong `src/`.

## 1. Thong so co ban cua v1

- 800 anh: train 566 / valid 117 / test 117.
- 899 box: `helmet` 381, `no helmet` 518.
- Anh khong co nhan (background): train 103, valid 29, test 21.
- Trung binh 1.12 box/anh.
- Do phan giai rat da dang: rong 185-4256 px (trung vi 635), cao 183-2832 px (trung vi 600).
- Kich thuoc vat the: median box `helmet` = 3.40% dien tich anh; **24.7% box helmet co dien tich < 1%** (vat the nho).

## 2. Phat hien 1: 287 anh ngoai mien giao thong (35.9%)

Trong luc ra soat nhan, phat hien **285 anh chan dung** (anh lam dep/toc, chuyen
gia, nguoi noi tieng...) va **2 anh khong phai canh giao thong** (hoc sinh trong
lop) duoc gan nhan `no helmet`. Cac anh nay:

- chiem 209/566 anh train, 36/117 valid, **42/117 anh test (35.9%)**;
- rat de doan dung nen lam metric lac quan;
- day mo hinh hoc "dau tran = no helmet" thay vi "nguoi di duong khong doi mu";
- lam lop `no helmet` tro nen dong hon thuc te (518 box, trong khi anh giao thong chi co 132 box `no helmet`).

Bang chung: `docs/audit/domain_features.csv`, `domain_candidates.csv`,
`portrait_images.csv` va cac contact sheet `domain_sheet_*.jpg`.

## 3. Phat hien 2: anh trung lap giua cac split

Dung dHash + xac minh pixel (anh xam 32x32, sai khac trung binh <= 12/255):

- **7 nhom anh trung lap**, trong do **4 nhom nam o nhieu split** (co nhom 17 anh cung mot canh video).
- De xuat loai 16 anh train + 11 anh valid; **khong loai anh test nao** de giu tap test goc lam chuan.
- Danh sach: `docs/audit/duplicates.csv`, `docs/audit/drop_list.csv`.

## 4. Phat hien 3: nhan sai / nhan trung

- **1 nhan sai ro rang**: anh `868_jpg.rf.d182...` (train) la nguoi doi mu bao hiem full-face
  nhung bi gan `no helmet` -> sua thanh `helmet`.
- **11 box trung lap** (IoU > 0.85, cung lop) tren 10 anh -> xoa box trung.
- Nhieu nguoi di duong doi mu khong duoc gan nhan hoac bi gan sai (vi du `169_...`,
  `145_...`, `163_...` trong tap test) -> **khong tu dong sua** vi can nguoi xac nhan;
  ghi vao phan han che cua bao cao va dung lam vi du phan tich loi.
- Chi tiet: `docs/audit/corrections.csv`, `docs/audit/audit_report.md`.

## 5. Hai phien ban dataset sau khi lam sach

| | train | valid | test | box train | box valid | box test |
|---|---|---|---|---|---|---|
| v1 (goc) | 566 | 117 | 117 | 633 | 136 | 130 |
| **v2a** (giu chan dung trong train/valid, test chi con giao thong) | 550 | 106 | 75 | 623 | 133 | 88 |
| **v2b** (bo chan dung o moi split) | 341 | 70 | 75 | 402 | 94 | 88 |

Phan bo lop tren tap test cua v2: **helmet 58 box / no helmet 30 box**, 21/75 anh khong co nhan (background).

Nhan xet quan trong: khi bo anh chan dung, lop `no helmet` trong train giam tu
353 box (v2a) xuong 132 box (v2b) — tuc la tren du lieu giao thong thuan tuy,
`helmet` moi la lop da so (270 vs 132), nguoc voi cam giac ban dau khi nhin v1.

## 6. He qua cho thiet ke thi nghiem

1. Tap test chinh thuc la **test cua v2 (75 anh, 88 box)** — sach mien, cong bang cho moi cau hinh.
   Van bao cao them ket qua tren test v1 (117 anh) de doi chieu voi bao cao cu.
2. E0 (baseline) va E1-E5 chay tren **v2a** (nhieu du lieu train hon).
3. Them **E7** chay dung E0 nhung tren **v2b** de tra loi cau hoi: anh chan dung trong train
   co giup gi cho bai toan giao thong khong? (thiet ke thi nghiem du lieu).
4. Test chi 75 anh / 88 box -> can bao khoang tin cay (bootstrap) va chay nhieu seed
   cho cau hinh cuoi, neu khong chenh lech 1-1.5% mAP co the chi la nhieu.
