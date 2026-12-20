# Đánh giá cho triển khai thực tế — mô hình cuối E2 (YOLOv8s, data v2c, imgsz 800)

Đo trên laptop RTX 3060 Laptop 6 GB / Ryzen 7 6800H, ngày 2026-12-19, chỉ suy luận (không train).
Tập đánh giá: test v2 (75 ảnh / 88 box) và valid v2c. Mô hình: `weights/e2_s{42,0,1}.pt`; baseline `weights/e0_s*.pt`.
Số liệu gốc: `docs/results/{robustness,speed,threshold,bootstrap}.{csv,md,json}`. Lệnh chạy ở cuối file.

## Tóm tắt

| Câu hỏi | Kết quả | Hệ quả khi triển khai |
|---|---|---|
| Cải tiến có thật không? | E2 + TTA hơn E0 **+0.031 mAP50-95, KTC 95% [+0.008, +0.054]** (bootstrap cặp, 3 seed mỗi bên) | Hơn baseline thật, không phải may mắn của tập test. |
| Con số mAP chắc đến đâu? | Mỗi mô hình: KTC 95% rộng khoảng **±0.10** (vd seed 42: 0.62 [0.53, 0.73]); giữa các seed lệch 0.016 | Test 75 ảnh quá nhỏ để hứa một con số; chỉ nên nói "khoảng 0.5–0.7". |
| Chạy thời gian thực được không? | GPU laptop: **60–77 FPS** (800, không TTA), **32 FPS** (800 + TTA). CPU: 9 FPS (800), 4 FPS (800 + TTA), 13 FPS (640) | Camera 25–30 FPS: dùng GPU; TTA chỉ khi có GPU. CPU: 640 không TTA hoặc xử lý cách khung. |
| Ảnh xấu thì sao? | Ở mức trung bình còn **84%** mAP (E2 + TTA). Yếu nhất: **mờ chuyển động** (57% ở mức 2, 27% ở mức 3) và **người ở xa** | Camera cần tốc độ màn trập nhanh; đặt camera đủ gần, góc rộng vừa phải. |
| Ngưỡng conf nào? | 0.25 (mặc định) đã gần tối ưu; 0.06 nếu ưu tiên bắt người không đội mũ | Xem mục 3. |

## 1. Độ tin cậy của số liệu (bootstrap theo ảnh, B = 2000)

| Mô hình | mAP50-95 test | KTC 95% |
|---|---|---|
| E2 s42 (800 + TTA) | 0.6205 | [0.526, 0.727] |
| E2 s0 (800 + TTA) | 0.5855 | [0.490, 0.700] |
| E2 s1 (800 + TTA) | 0.5794 | [0.489, 0.693] |
| E0 s42 (640) | 0.5603 | [0.469, 0.673] |
| E0 s0 (640) | 0.5707 | [0.482, 0.681] |
| E0 s1 (640) | 0.5607 | [0.468, 0.670] |
| **Hiệu E2 − E0 (TB 3 seed, cặp)** | **+0.0312** | **[+0.008, +0.054]**, chỉ 0.5% số lần lấy mẫu E2 ≤ E0 |

- Lấy mẫu cặp (cùng bộ ảnh cho cả hai mô hình) nên khoảng tin cậy của **hiệu** hẹp hơn nhiều so với khoảng của từng mô hình:
  hai mô hình cùng khó/dễ trên cùng ảnh.
- mAP ở đây tính từ dự đoán từng ảnh, thấp hơn `model.val` khoảng 0.005–0.01 (khác cách resize theo lô); không ảnh hưởng so sánh.

## 2. Độ bền khi ảnh xấu (9 kiểu biến dạng × 3 mức, mAP50-95)

Ảnh minh họa mức 2: `docs/results/robustness_examples.jpg`. % = so với ảnh sạch của chính mô hình đó.

| Biến dạng | Mức | **E2 800 + TTA** (3 seed) | E2 800 không TTA (s42) | E0 640 (s42) |
|---|---|---|---|---|
| Ảnh sạch | — | **0.611 ± 0.017** | 0.599 | 0.574 |
| Mờ Gauss | 1 / 2 / 3 | 0.592 / 0.505 / 0.302 (97 / 83 / 49%) | 0.577 / 0.390 / 0.170 | 0.554 / 0.458 / 0.287 |
| **Mờ chuyển động** | 1 / 2 / 3 | 0.518 / 0.351 / 0.165 (**85 / 57 / 27%**) | 0.503 / 0.246 / 0.073 | 0.473 / 0.333 / 0.162 |
| Thiếu sáng | 1 / 2 / 3 | 0.585 / 0.561 / 0.487 (96 / 92 / 80%) | 0.576 / 0.547 / 0.460 | 0.536 / 0.496 / 0.411 |
| Chói sáng | 1 / 2 / 3 | 0.567 / 0.476 / 0.365 (93 / 78 / 60%) | 0.564 / 0.463 / 0.339 | 0.538 / 0.452 / 0.336 |
| Nhiễu | 1 / 2 / 3 | 0.599 / 0.546 / 0.391 (98 / 89 / 64%) | 0.548 / 0.441 / 0.248 | 0.542 / 0.454 / 0.274 |
| Nén JPEG | 1 / 2 / 3 | 0.594 / 0.543 / 0.435 (97 / 89 / 71%) | 0.590 / 0.513 / 0.315 | 0.559 / 0.484 / 0.359 |
| Sương mù | 1 / 2 / 3 | 0.580 / 0.547 / 0.492 (95 / 89 / 80%) | 0.535 / 0.477 / 0.408 | 0.538 / 0.523 / 0.471 |
| Độ phân giải thấp | 1 / 2 / 3 | 0.587 / 0.541 / 0.483 (96 / 89 / 79%) | 0.572 / 0.485 / 0.377 | 0.552 / 0.490 / 0.421 |
| **Người ở xa** (thu nhỏ 0.75 / 0.5 / 0.35) | 1 / 2 / 3 | 0.593 / 0.529 / 0.386 (97 / 87 / **63%**) | 0.617 / 0.551 / 0.409 | 0.598 / 0.548 / 0.409 |
| **Trung bình** | 1 / 2 / 3 | **0.579 / 0.511 / 0.389 (95 / 84 / 64%)** | 0.565 / 0.457 / 0.311 (94 / 76 / 52%) | 0.543 / 0.471 / 0.348 (95 / 82 / 61%) |

**Diễn giải**
- **TTA là thứ giữ độ bền.** Không có TTA, E2 (imgsz 800) còn kém bền hơn E0 với mờ, nhiễu, sương mù
  (trung bình mức 2: 76% so với 82%). Có TTA, E2 tốt nhất ở hầu hết các mục. Lợi ích của TTA lớn nhất đúng lúc ảnh xấu
  (+0.054 ở mức 2, so với +0.012 ở ảnh sạch; cột TTA là trung bình 3 seed, cột không TTA chỉ có seed 42).
- **Mờ chuyển động là rủi ro số 1** với xe máy đang chạy: mức 2 (kernel 13 px) đã mất 43% mAP. Đây là giới hạn của dữ liệu train
  (ảnh tĩnh, rõ nét), không sửa được bằng ngưỡng.
- **Người ở xa**: E2 + TTA kém E0 ở mức 2–3 (0.529 so với 0.548; 0.386 so với 0.409). Khớp với điểm yếu nhóm box nhỏ
  đã thấy từ ngày 1 (P/R small ~0.25). Thu nhỏ nhẹ (mức 1) lại không hại, có lúc còn tốt hơn ảnh gốc.
- **Ánh sáng** (tối, chói) và **nén/độ phân giải thấp**: giữ được 80–90% ở mức vừa, chấp nhận được cho camera giao thông thường.
- Đây là biến dạng tổng hợp, không thay được ảnh thật ban đêm, mưa, ngược sáng.

## 3. Ngưỡng tin cậy (chọn trên valid v2c, 800 + TTA, TB 3 seed, IoU 0.5)

| Mục tiêu | conf | Tập | helmet P / R | **no helmet P / R** | no helmet F1 |
|---|---|---|---|---|---|
| Mặc định | 0.25 | valid | 0.70 / 0.88 | 0.71 / 0.85 | 0.77 |
| | | test | 0.63 / 0.78 | **0.87 / 0.91** | 0.89 |
| Cân bằng (max F1 trên valid) | 0.405 | valid | 0.74 / 0.87 | 0.74 / 0.80 | 0.77 |
| | | test | 0.69 / 0.75 | 0.90 / 0.87 | 0.88 |
| An toàn (recall no helmet valid ≥ 0.90) | 0.061 | valid | 0.57 / 0.90 | 0.65 / 0.90 | 0.75 |
| | | test | 0.54 / 0.82 | 0.77 / **0.93** | 0.84 |

- **Khuyến nghị**: giữ **0.25** cho ứng dụng chung. F1 trên valid gần như bằng mức tối ưu (0.77 so với 0.77), nên không cần chỉnh.
- Hệ thống **cảnh báo vi phạm có người duyệt lại**: dùng **0.06**. Bắt thêm người không đội mũ (recall test 0.91 → 0.93),
  đổi lại cứ khoảng 4 cảnh báo có 1 nhầm (P 0.77).
- Hệ thống **tự động phạt** (không người duyệt): cần P cao, dùng ≥ 0.4, và vẫn nên có người kiểm tra; mô hình chưa đủ tin cậy
  để quyết định một mình.
- Lớp `helmet` có P trên test thấp (0.63) một phần do nhãn test thiếu (15–18 box `FP:possible_missing_label` ở phân tích lỗi).

## 4. Tốc độ (batch 1, ảnh nạp sẵn trong RAM, `weights/e2_s42.pt`: 11.1 M tham số, 28.6 GFLOPs @640, 22.6 MB)

| Thiết bị | imgsz | TTA | Số | ms/ảnh | p95 | **FPS** |
|---|---|---|---|---|---|---|
| RTX 3060 Laptop | 640 | không | fp16 | 11.9 | 20.2 | 84 |
| RTX 3060 Laptop | 800 | không | fp32 | 12.9 | 17.5 | 77 |
| RTX 3060 Laptop | 800 | không | fp16 | 16.6 | 27.0 | 60 |
| RTX 3060 Laptop | **800** | **có** | fp16 | 31.1 | 41.7 | **32** |
| Ryzen 7 6800H (CPU) | 640 | không | fp32 | 75.6 | 99.5 | 13 |
| Ryzen 7 6800H (CPU) | 800 | không | fp32 | 111.8 | 146.0 | 9 |
| Ryzen 7 6800H (CPU) | 800 | có | fp32 | 249.7 | 291.8 | 4 |

- TTA tốn khoảng **2×** thời gian (chạy 3 phiên bản ảnh). Cấu hình cuối (800 + TTA) vẫn đạt 32 FPS trên GPU laptop: đủ cho 1 camera 25–30 FPS.
- fp16 không nhanh hơn fp32 ở batch 1 với mô hình nhỏ này trên GPU laptop (chênh nằm trong dao động xung nhịp); muốn nhanh hơn
  thì xuất TensorRT/ONNX (chưa đo).
- Không đo thời gian giải mã video / đọc camera; thực tế chậm hơn bảng vài ms mỗi khung.

## 5. Kết luận về khả năng đưa vào dự án thực tế

**Dùng được** cho: demo, nghiên cứu, hệ thống cảnh báo **có người duyệt**, camera cố định ở gần, đủ sáng, có GPU.

**Chưa nên** dùng cho: phạt tự động, camera xa / góc rộng (người nhỏ), xe chạy nhanh với camera màn trập chậm, chỉ có CPU ở 800 + TTA.

**Hạn chế chưa đo được**
1. **Lệch miền**: toàn bộ dữ liệu từ một nguồn (ảnh đường phố, ban ngày). Chưa có ảnh camera giao thông thật, ban đêm thật, mưa.
2. **Video**: chưa đo độ ổn định theo thời gian (nhấp nháy giữa các khung). Thực tế nên làm mượt qua nhiều khung (tracking + bỏ phiếu).
3. Test chỉ 75 ảnh / 88 box: con số tuyệt đối có sai số ±0.10.

**Việc nên làm nếu triển khai thật**: thu thêm ảnh từ đúng camera sẽ dùng (kể cả ban đêm, xe chạy), thêm aug mờ chuyển động khi train,
gắn tracker (ByteTrack có sẵn trong Ultralytics) để quyết định theo nhiều khung thay vì một khung.

## Lệnh tái lập (laptop, Python 3.15 có torch CUDA)

```
py -3.15 -m src.validation.robustness --models e2_s42:800:tta e2_s0:800:tta e2_s1:800:tta e2_s42:800 e0_s42:640 --workers 0
py -3.15 -m src.validation.speed_bench --weights weights/e2_s42.pt
py -3.15 -m src.validation.deploy_threshold --weights e2_s42 e2_s0 e2_s1 --imgsz 800 --tta
py -3.15 -m src.validation.bootstrap_ci --a e2_s42:800:tta e2_s0:800:tta e2_s1:800:tta --b e0_s42:640 e0_s0:640 e0_s1:640
```
