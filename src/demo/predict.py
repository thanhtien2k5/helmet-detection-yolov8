"""Du doan tren du lieu moi: 1 anh, 1 thu muc anh, hoac video.

Day la phan "chuc nang du doan tren du lieu moi" theo yeu cau cua bai tap lon.
Script luu anh/video da ve box va mot file CSV thong ke so luong helmet /
no helmet cho tung anh.

Mac dinh dung cau hinh cuoi da chon tren valid (docs/results/final_inference.md):
weights/e2_s42.pt, imgsz 800, TTA bat, conf 0.25 (docs/results/threshold.md).

Chay:
    python -m src.demo.predict --source anh.jpg
    python -m src.demo.predict --source thu_muc_anh/ --out outputs/demo
    python -m src.demo.predict --source video.mp4 --no-tta          # video: tat TTA de nhanh gap doi
    python -m src.demo.predict --source anh.jpg --conf 0.06          # che do canh bao: it bo sot nguoi khong doi mu
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from ..core.common import CLASS_NAMES, ensure_dirs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights/e2_s42.pt", help="mac dinh: mo hinh cuoi E2 seed 42")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="outputs/predict")
    ap.add_argument("--imgsz", type=int, default=800, help="800 = do phan giai luc train cua E2")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                    help="test-time augmentation (lat ngang + da ti le); --no-tta de nhanh gap doi")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    ensure_dirs()
    # Bat buoc duong dan tuyet doi: neu de tuong doi, Ultralytics se ghi vao
    # runs_dir/... (vd runs/detect/outputs/demo) thay vi outputs/demo.
    out_dir = Path(args.out).expanduser()
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(args.weights)
    source = Path(args.source)
    is_video = source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    results = model.predict(
        source=str(source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        augment=args.tta,
        device=args.device or None,
        save=True,
        project=str(out_dir),
        name="runs",
        exist_ok=True,
        verbose=False,
    )

    rows = []
    for r in results:
        name = Path(r.path).name
        counts = Counter()
        if r.boxes is not None:
            for c in r.boxes.cls.cpu().numpy().astype(int):
                counts[CLASS_NAMES.get(int(c), str(c))] += 1
        rows.append({
            "file": name,
            "helmet": counts.get("helmet", 0),
            "no_helmet": counts.get("no helmet", 0),
            "total": sum(counts.values()),
        })

    if not is_video:
        csv_path = out_dir / "counts.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["file", "helmet", "no_helmet", "total"])
            w.writeheader()
            w.writerows(rows)
        print(f"[predict] {len(rows)} anh -> {out_dir / 'runs'}")
        print(f"[predict] thong ke: {csv_path}")
    else:
        print(f"[predict] video -> {out_dir / 'runs'}")

    for row in rows[:20]:
        flag = "  <-- CO NGUOI KHONG DOI MU" if row["no_helmet"] else ""
        print(f"[predict] {row['file']}: helmet={row['helmet']} no_helmet={row['no_helmet']}{flag}")
    n_viol = sum(1 for r in rows if r["no_helmet"])
    print(f"[predict] cau hinh: {Path(args.weights).name}, imgsz {args.imgsz}, TTA {'bat' if args.tta else 'tat'}, conf {args.conf}")
    if not is_video:
        print(f"[predict] {n_viol}/{len(rows)} anh co nguoi khong doi mu")


if __name__ == "__main__":
    main()
