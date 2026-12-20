"""Quet cau hinh suy luan (imgsz va TTA) tren valid va test.

Khong train lai. Dung de tra loi:
  - Co nen infer o do phan giai cao hon luc train khong?
  - TTA (augment=True) co cai thien khong?
  - Chon cau hinh theo VALID (v2c - sach), bao cao ca test.

Chay:
    python -m src.modeling.sweep_infer --weights weights/e0_s42.pt \
        --data configs/data_v2a_resolved.yaml --val-data configs/data_v2c_resolved.yaml \
        --tag e0_sweep --imgsz 640 800 960 --tta
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from ..core.common import DOCS_DIR, PROJECT_ROOT, ensure_dirs
from .train import metrics_to_dict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="configs/data_v2a_resolved.yaml", help="yaml dung cho split test")
    ap.add_argument("--val-data", default=None, help="yaml dung cho split val (mac dinh = --data)")
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640])
    ap.add_argument("--tta", action="store_true", help="quet them augment=True")
    ap.add_argument("--tag", default="infer_sweep")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8, help="so tien trinh nap du lieu (0 neu DataLoader bi crash, vd Windows + Python 3.15)")
    ap.add_argument("--tie-tol", type=float, default=0.005, help="chenh val nho hon muc nay thi chon cau hinh re hon (imgsz nho, khong TTA)")
    args = ap.parse_args()

    ensure_dirs()
    test_data = Path(args.data)
    if not test_data.is_absolute():
        test_data = PROJECT_ROOT / test_data
    val_data = test_data
    if args.val_data:
        val_data = Path(args.val_data)
        if not val_data.is_absolute():
            val_data = PROJECT_ROOT / val_data

    from ultralytics import YOLO

    model = YOLO(args.weights)
    out_dir = DOCS_DIR / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, data in (("val", val_data), ("test", test_data)):
        for imgsz in args.imgsz:
            for tta in ([False, True] if args.tta else [False]):
                t0 = time.time()
                metrics = model.val(
                    data=str(data), split=split, imgsz=imgsz, device=args.device,
                    augment=tta, verbose=False, plots=False, workers=args.workers,
                )
                sec = round(time.time() - t0, 1)
                m = metrics_to_dict(metrics)
                pc = m.get("per_class", {})
                row = {
                    "split": split,
                    "imgsz": imgsz,
                    "tta": int(tta),
                    "precision": m.get("precision"),
                    "recall": m.get("recall"),
                    "map50": m.get("map50"),
                    "map50_95": m.get("map50_95"),
                    "p_helmet": pc.get("helmet", {}).get("precision"),
                    "r_helmet": pc.get("helmet", {}).get("recall"),
                    "map50_95_helmet": pc.get("helmet", {}).get("map50_95"),
                    "map50_95_nohelmet": pc.get("no helmet", {}).get("map50_95"),
                    "seconds": sec,
                }
                rows.append(row)
                print(
                    f"[sweep] {split:4} imgsz={imgsz} tta={int(tta)} "
                    f"mAP50-95={row['map50_95']:.4f} mAP50={row['map50']:.4f} "
                    f"P={row['precision']:.4f} R={row['recall']:.4f} ({sec}s)"
                )

    fields = list(rows[0].keys())
    with open(out_dir / "sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def f4(x):
        return f"{float(x):.4f}"

    md = [f"# Quet cau hinh suy luan - {args.tag}", "", f"- weights: `{args.weights}`", ""]
    md.append("| split | imgsz | TTA | P | R | mAP50 | mAP50-95 | helmet mAP50-95 | no helmet mAP50-95 | giay |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        md.append(
            f"| {r['split']} | {r['imgsz']} | {'co' if r['tta'] else 'khong'} | "
            f"{f4(r['precision'])} | {f4(r['recall'])} | {f4(r['map50'])} | {f4(r['map50_95'])} | "
            f"{f4(r['map50_95_helmet'])} | {f4(r['map50_95_nohelmet'])} | {r['seconds']} |"
        )
    val_rows = [r for r in rows if r["split"] == "val"]
    if val_rows:
        # Quy tac chon (chot truoc, 2026-12-20): lay cac cau hinh co val mAP50-95 cach tot nhat < tie_tol,
        # roi chon cau hinh re nhat: imgsz nho nhat, uu tien khong TTA.
        top = max(r["map50_95"] for r in val_rows)
        near = [r for r in val_rows if top - r["map50_95"] < args.tie_tol]
        best = min(near, key=lambda r: (r["imgsz"], r["tta"]))
        test_best = next((r for r in rows if r["split"] == "test" and r["imgsz"] == best["imgsz"] and r["tta"] == best["tta"]), None)
        md += ["", f"**Chon theo val:** imgsz={best['imgsz']}, TTA={'co' if best['tta'] else 'khong'} "
                   f"(val mAP50-95={f4(best['map50_95'])}; cao nhat {f4(top)}; nguong hoa {args.tie_tol})."]
        if test_best:
            md += [f"**Test cua cau hinh da chon:** mAP50-95={f4(test_best['map50_95'])}, mAP50={f4(test_best['map50'])}."]
        import json
        (out_dir / "choice.json").write_text(json.dumps({
            "imgsz": best["imgsz"], "tta": bool(best["tta"]), "val_map50_95": best["map50_95"],
            "test_map50_95": test_best["map50_95"] if test_best else None, "tie_tol": args.tie_tol,
        }, indent=2), encoding="utf-8")
    md += ["", "Ghi chu: chi chon cau hinh theo cot `val`; cot `test` chi de bao cao sau khi da chon."]
    (out_dir / "sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[sweep] luu: {out_dir / 'sweep.csv'}")
    print(f"[sweep] luu: {out_dir / 'sweep.md'}")


if __name__ == "__main__":
    main()
