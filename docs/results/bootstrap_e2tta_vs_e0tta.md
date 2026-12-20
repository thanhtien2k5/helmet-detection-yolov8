# Bootstrap tren tap test (75 anh, B = 2000, lay mau theo anh, cap)

| mo hinh | mAP50-95 (toan bo test) | KTC 95% |
|---|---|---|
| e2_s42:800:tta | 0.6206 | [0.5263, 0.7276] |
| e2_s0:800:tta | 0.5861 | [0.4900, 0.6998] |
| e2_s1:800:tta | 0.5790 | [0.4883, 0.6914] |
| e0_s42:800:tta | 0.5892 | [0.4867, 0.7006] |
| e0_s0:800:tta | 0.6026 | [0.5058, 0.7177] |
| e0_s1:800:tta | 0.5824 | [0.4865, 0.6850] |

- Nhom A (e2_s42:800:tta, e2_s0:800:tta, e2_s1:800:tta): TB 0.5952, KTC 95% [0.5054, 0.7024]
- Nhom B (e0_s42:800:tta, e0_s0:800:tta, e0_s1:800:tta): TB 0.5914, KTC 95% [0.4945, 0.6963]
- **Hieu A − B: +0.0038, KTC 95% [-0.0161, +0.0250], ty le lan lay mau A <= B: 0.307**

Ghi chu: mAP tinh bang du doan tung anh (letterbox), co the lech nhe so voi model.val (rect batch).
