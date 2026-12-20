# Nguong tin cay cho trien khai — e2_s42, e2_s0, e2_s1 (imgsz 800, TTA co)

Chon tren valid v2c, test chi de bao cao. IoU 0.5. Gia tri = trung binh +- std tren cac seed.

| muc tieu | conf | split | helmet P | helmet R | no helmet P | no helmet R | no helmet F1 |
|---|---|---|---|---|---|---|---|
| mac dinh 0.25 | 0.25 | valid | 0.700 | 0.880 | 0.710 +- 0.055 | 0.846 +- 0.014 | 0.771 |
| mac dinh 0.25 | 0.25 | test | 0.628 | 0.779 | 0.865 +- 0.044 | 0.911 +- 0.019 | 0.887 |
| can bang (max F1 valid) | 0.405 | valid | 0.742 | 0.868 | 0.740 +- 0.062 | 0.795 +- 0.030 | 0.766 |
| can bang (max F1 valid) | 0.405 | test | 0.687 | 0.754 | 0.895 +- 0.056 | 0.874 +- 0.044 | 0.884 |
| an toan (recall no helmet valid >= 0.90) | 0.061 | valid | 0.570 | 0.899 | 0.647 +- 0.056 | 0.900 +- 0.004 | 0.752 |
| an toan (recall no helmet valid >= 0.90) | 0.061 | test | 0.540 | 0.822 | 0.774 +- 0.040 | 0.926 +- 0.013 | 0.843 |
