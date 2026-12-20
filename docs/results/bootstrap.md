# Bootstrap tren tap test (75 anh, B = 2000, lay mau theo anh, cap)

| mo hinh | mAP50-95 (toan bo test) | KTC 95% |
|---|---|---|
| e2_s42:800:tta | 0.6205 | [0.5263, 0.7273] |
| e2_s0:800:tta | 0.5855 | [0.4898, 0.6995] |
| e2_s1:800:tta | 0.5794 | [0.4894, 0.6925] |
| e0_s42:640 | 0.5603 | [0.4686, 0.6734] |
| e0_s0:640 | 0.5707 | [0.4815, 0.6811] |
| e0_s1:640 | 0.5607 | [0.4676, 0.6703] |

- Nhom A (e2_s42:800:tta, e2_s0:800:tta, e2_s1:800:tta): TB 0.5951, KTC 95% [0.5054, 0.7025]
- Nhom B (e0_s42:640, e0_s0:640, e0_s1:640): TB 0.5639, KTC 95% [0.4742, 0.6715]
- **Hieu A − B: +0.0312, KTC 95% [+0.0083, +0.0540], ty le lan lay mau A <= B: 0.005**

Ghi chu: mAP tinh bang du doan tung anh (letterbox), co the lech nhe so voi model.val (rect batch).
