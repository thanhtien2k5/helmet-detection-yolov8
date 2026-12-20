# Toc do suy luan — e2_s42.pt

11.14 M tham so, 28.6 GFLOPs (o 640), file 22.6 MB. Batch 1, anh nap san trong RAM.

| thiet bi | imgsz | TTA | do chinh xac so | ms/anh (TB) | ms p95 | FPS | tien xu ly | mo hinh | hau xu ly |
|---|---|---|---|---|---|---|---|---|---|
| GPU NVIDIA GeForce RTX 3060 Laptop GPU | 640 | khong | fp16 | 11.9 | 20.2 | 83.8 | 1.2 | 9.4 | 0.9 |
| GPU NVIDIA GeForce RTX 3060 Laptop GPU | 800 | khong | fp32 | 12.9 | 17.5 | 77.2 | 2.0 | 9.6 | 0.9 |
| GPU NVIDIA GeForce RTX 3060 Laptop GPU | 800 | khong | fp16 | 16.6 | 27.0 | 60.4 | 2.4 | 12.4 | 1.2 |
| GPU NVIDIA GeForce RTX 3060 Laptop GPU | 800 | co | fp16 | 31.1 | 41.7 | 32.1 | 2.0 | 27.7 | 1.0 |
| CPU AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD | 640 | khong | fp32 | 75.6 | 99.5 | 13.2 | 1.4 | 73.0 | 0.7 |
| CPU AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD | 800 | khong | fp32 | 111.8 | 146.0 | 8.9 | 2.2 | 107.8 | 0.8 |
| CPU AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD | 800 | co | fp32 | 249.7 | 291.8 | 4.0 | 2.1 | 246.1 | 0.8 |
