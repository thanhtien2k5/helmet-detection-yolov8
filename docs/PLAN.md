# Ke hoach thuc hien (12 ngay)

Cap nhat: da xong Giai doan 0-2 (code, EDA, lam sach du lieu) va **E0 (3 seed) tren Colab**.
Dang o buoc chay cac cau hinh cai tien theo thu tu moi: **E2 -> E3 -> E7 -> E8** (E1 ha uu tien vi da co bang chung overfit).
Phan tich chien luoc cai tien: `docs/IMPROVEMENT_PLAN.md`.

## Quy uoc

- Moi thi nghiem = mot file `configs/exp/<id>.yaml`, chay bang `python -m src.modeling.train --exp <id> --data <yaml>`.
- Ket qua tu dong ghi vao `results/experiments.csv`; hinh/so chi tiet vao `docs/eval/<tag>/`.
- Tap test chinh thuc: `configs/data_v2a_resolved.yaml` (test 75 anh giao thong).
- Baseline: E0. Moi cau hinh cai tien chi doi MOT bien so voi dong truoc.
- Khong chinh tham so hay sua nhan dua tren ket qua test. Moi thay doi nhan ghi vao `docs/audit/corrections.csv`.

## Ma tran thi nghiem

| ID | Du lieu | Thay doi so voi truoc | Muc dich | Trang thai |
|---|---|---|---|---|
| E0-v1 | data_v1 | 50 epoch, 640 (cau hinh goc) | tai lap so lieu bao cao cu (P 0.802 / R 0.885 / mAP50 0.863 / mAP50-95 0.626) | bo qua (so cu tu env khac; khong cung test) |
| E0 | data_v2a | YOLOv8s, 640, 100 epoch | baseline tren du lieu da lam sach | **xong 3 seed (42, 0, 1)**: mAP50-95 **0.5707 +- 0.0064**, P 0.8166, R 0.8088, mAP50 0.8082 |
| E1 | data_v2a | 150 epoch, patience 40, close_mosaic 20 | mo hinh co hoi tu chua | **ha uu tien**: val loss di ngang tu epoch ~70, val mAP50-95 0.701@82 -> 0.7007@100; train box loss 0.386 vs val 0.832 -> overfit, hoc them khong giup |
| E2 | data_v2a | imgsz 800, batch 10 | vat the nho (small: P 0.217 / R 0.278; 18 FP + 13 FN) | **uu tien 1** |
| E3 | data_v2a | E2 + aug tuned (mosaic .8, mixup .1, scale .6, degrees 10, shear 2, perspective .0005) | chong overfit (train loss giam, val ngang), da dang goc do / canh dong (7 FN crowded) | **uu tien 2** |
| E7 | data_v2b | nhu E0 nhung bo 209 chan dung khoi train + 36 khoi valid | can bang lop giong test (v2a 270 helmet/353 no-helmet vs v2b 270/132; test 58/30), dung mien | **uu tien 3** |
| E8 | data_v2c | nhu E0 nhung valid sach v2b (train van v2a) | tach rieng hieu ung chon checkpoint theo valid nhiem chan dung (val 0.704 vs test 0.573): E8-E0 = valid, E7-E8 = train | **uu tien 4** |
| E6 | - | quet suy luan: imgsz luc test (640/800/960) + TTA, chon tren valid v2c | toi uu nguong/do phan giai/TTA, khong train lai (`src/modeling/sweep_infer.py`) | sau cung |
| E4 | data_v2a | imgsz 960, batch 8 | diem bao hoa cua do phan giai | tuy chon |
| E5 | data_v2a | YOLOv8m, 800, batch 6 | nang luc mo hinh | tuy chon |
| E9 | du lieu tot nhat | to hop thay doi thang (vd v2c/v2b + 800 + aug) | cau hinh cuoi (final) | sau khi co ket qua E2-E8 |

Thu tu uu tien: E0 (xong) -> E2 -> E3 -> E7 -> E8 -> chay seed 0/1 cho cau hinh thang -> E6 -> (E9 neu ghep thang) -> E4/E5 neu con thoi gian.
Bat buoc: E0 va cau hinh tot nhat chay them seed 0, 1 (tong 3 seed) de bao mean +- std.
Quy tac ket luan: chenh lech mAP50-95 > 0.01 va/hoac CI khong chong lan moi coi la cai thien.

Ket qua E0: xem `docs/eval/e0/error_analysis.md`, `docs/eval/e0/report.md`, `docs/results/summary_table.md`.
Luu y: backup Drive moi chi co weights seed 42 (`weights/e0_s42.pt`); so lieu seed 0/1 da khoi phuc tu
output notebook vao `results/experiments.csv`, con weights/curve seed 0/1 chua co trong backup.

## Lich

- **Ngay 1** (xong): repo, script, EDA, dedup, audit nhan, dataset v2a/v2b, notebook Colab.
- **Ngay 2** (xong): E0 3 seed tren Colab (16 phut/lan); `src.modeling.analyze` e0; viet `error_analysis.md`.
- **Ngay 3** (xong): E0 3 seed tren Colab (16 phut/lan); `src.modeling.analyze` e0; viet `error_analysis.md`; bo sung `IMPROVEMENT_PLAN.md`, config E8, `src/modeling/sweep_infer.py`, yaml v2c.
- **Ngay 3-4** (dang lam): E2, E3 tren Colab (~1.5-2h GPU); backup ngay sau moi lan.
- **Ngay 4**: E7, E8 (~30-40 phut).
- **Ngay 5**: chay seed 0, 1 cho cau hinh thang; E6 quet suy luan; E9 neu ghep duoc.
- **Ngay 6**: `src.modeling.analyze` cho cau hinh chinh; `src.modeling.report_tables`; doc bao cao loi.
- **Ngay 7**: demo (Gradio/Streamlit hoac `src.demo.predict.py` + anh mau), kiem tra video; chon 12-15 anh minh hoa.
- **Ngay 8-9**: bao cao 15-20 trang theo rubric + slide.
- **Ngay 10-11**: buffer, chay lai tu README tren Colab moi, chuan bi van dap.

## San pham can co truoc khi nop

- [ ] `results/experiments.csv` du cac dong E0-E3, E7 (+ seed) va bang `docs/results/summary_table.md`
- [ ] `docs/eval/<tag>/report.md` cho E0 va cau hinh tot nhat
- [ ] Khoang tin cay bootstrap + nhan xet chenh lech co y nghia hay khong
- [ ] Demo du doan anh/video + anh chup man hinh
- [ ] Bao cao: co bang EDA, bang lam sach du lieu, bang ablation, anh loi, han che
- [ ] Slide + bang phan cong
- [ ] README chay lai duoc tu dau

## Rui ro

- Test 75 anh -> mAP dao dong manh: luon bao CI, ket luan dua vao nhieu seed + nhieu chi so.
- Nhan test con sai/ thieu (da thay o 145, 163, 169): neu sua thi phai danh gia lai TAT CA cau hinh tren cung test moi.
- Colab ngat: luu project + runs vao Drive, moi phien chay 1-2 thi nghiem.
- Them du lieu ngoai (neu lam): phai cung dinh dang 2 lop, cung domain giao thong; chi giu neu test v2 cai thien.
