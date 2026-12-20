"""Do toc do suy luan (latency, FPS) tren GPU va CPU, batch 1, giong camera xu ly tung khung hinh.

Anh duoc nap san vao RAM (khong tinh thoi gian doc file). Moi cau hinh: khoi dong 10 anh, roi do tren
N anh test. Bao cao ms/anh (tien xu ly + mo hinh + hau xu ly), p95 va FPS.

Chay:
    python -m src.validation.speed_bench --weights weights/e2_s42.pt
Ket qua: docs/results/speed.csv (+ .md)
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from ..core.common import DOCS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT

TEST_IMG = PROCESSED_DATA_DIR / "helmet_dataset_v2a" / "test" / "images"

# (thiet bi, imgsz, tta, half, so anh do)
CONFIGS = [
    ("0", 640, False, True, 75),
    ("0", 800, False, False, 75),
    ("0", 800, False, True, 75),
    ("0", 800, True, True, 75),
    ("cpu", 640, False, False, 30),
    ("cpu", 800, False, False, 30),
    ("cpu", 800, True, False, 15),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights/e2_s42.pt")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    wpath = Path(args.weights)
    if not wpath.is_absolute():
        wpath = PROJECT_ROOT / wpath
    imgs = [cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR) for p in sorted(TEST_IMG.glob("*.jpg"))]
    model = YOLO(str(wpath))
    n_params = sum(x.numel() for x in model.model.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(model.model, 640))
    except Exception:
        gflops = float("nan")
    info = (None, n_params, None, gflops)
    print(f"model {wpath.name}: {info[1] / 1e6:.2f} M tham so, {info[3]:.1f} GFLOPs @640, file {wpath.stat().st_size / 1e6:.1f} MB")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-"
    import platform
    cpu = platform.processor() or "cpu"

    rows = []
    for dev, imgsz, tta, half, n in CONFIGS:
        if dev != "cpu" and not torch.cuda.is_available():
            continue
        kw = dict(imgsz=imgsz, augment=tta, half=half, device=dev, conf=0.25, verbose=False)
        for im in imgs[:10]:
            model.predict(im, **kw)
        times, parts = [], np.zeros(3)
        for im in imgs[:n]:
            if dev != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = model.predict(im, **kw)[0]
            if dev != "cpu":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
            parts += [r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]]
        t = np.array(times)
        row = {"device": "GPU " + gpu if dev != "cpu" else "CPU " + cpu, "imgsz": imgsz, "tta": int(tta),
               "precision": "fp16" if half else "fp32", "n_images": n,
               "ms_mean": round(float(t.mean()), 1), "ms_p95": round(float(np.percentile(t, 95)), 1),
               "fps": round(1000.0 / float(t.mean()), 1),
               "ms_pre": round(parts[0] / n, 1), "ms_model": round(parts[1] / n, 1), "ms_post": round(parts[2] / n, 1)}
        rows.append(row)
        print(row, flush=True)

    out = DOCS_DIR / "results" / "speed.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Toc do suy luan — {wpath.name}", "",
             f"{info[1] / 1e6:.2f} M tham so, {info[3]:.1f} GFLOPs (o 640), file {wpath.stat().st_size / 1e6:.1f} MB. Batch 1, anh nap san trong RAM.", "",
             "| thiet bi | imgsz | TTA | do chinh xac so | ms/anh (TB) | ms p95 | FPS | tien xu ly | mo hinh | hau xu ly |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['device']} | {r['imgsz']} | {'co' if r['tta'] else 'khong'} | {r['precision']} | {r['ms_mean']} | {r['ms_p95']} | "
                     f"{r['fps']} | {r['ms_pre']} | {r['ms_model']} | {r['ms_post']} |")
    (out.with_suffix(".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
