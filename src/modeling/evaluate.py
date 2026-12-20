"""Danh gia mot file trong so co san tren tap test (hoac valid).

Dung khi can danh gia lai best.pt cu, hoac danh gia lai sau khi sua nhan
ma khong muon train lai.

Chay:
    python -m src.modeling.evaluate --weights weights/e0_s42.pt --tag e0_v1_test
    python -m src.modeling.evaluate --weights weights/legacy_v1_yolov8s_50ep.pt --tag legacy_baseline --imgsz 640
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ..core.common import CLASS_NAMES, DOCS_DIR, PROJECT_ROOT, ensure_dirs, save_json
from .train import metrics_to_dict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="configs/data_v2a_resolved.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--workers", type=int, default=8, help="so tien trinh nap du lieu (0 tren Windows + Python 3.15)")
    args = ap.parse_args()

    ensure_dirs()
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path

    from ultralytics import YOLO

    model = YOLO(args.weights)
    metrics = model.val(data=str(data_path), split=args.split, imgsz=args.imgsz, device=args.device, verbose=False, workers=args.workers)
    m = metrics_to_dict(metrics)

    out_dir = DOCS_DIR / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"weights": args.weights, "split": args.split, "imgsz": args.imgsz, "metrics": m}, out_dir / "ultralytics_metrics.json")

    with open(out_dir / "ultralytics_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "map50", "map50_95"])
        w.writeheader()
        for name, v in m.get("per_class", {}).items():
            w.writerow({"class": name, **v})

    print(f"[evaluate] P={m['precision']:.4f} R={m['recall']:.4f} mAP50={m['map50']:.4f} mAP50-95={m['map50_95']:.4f}")
    for name in CLASS_NAMES.values():
        v = m.get("per_class", {}).get(name)
        if v:
            print(f"[evaluate] {name}: P={v['precision']:.4f} R={v['recall']:.4f} mAP50={v['map50']:.4f} mAP50-95={v['map50_95']:.4f}")
    print(f"[evaluate] luu: {out_dir}")


if __name__ == "__main__":
    main()
