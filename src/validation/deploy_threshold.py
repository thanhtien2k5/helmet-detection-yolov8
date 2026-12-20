"""Chon nguong tin cay (conf) cho trien khai, chon tren VALID v2c, bao cao tren test.

Hai muc tieu:
  - can bang: conf cho F1 trung binh 2 lop cao nhat;
  - an toan: conf lon nhat ma recall lop 'no helmet' tren valid van >= --target-recall
    (uu tien khong bo sot nguoi khong doi mu, chap nhan bao nham nhieu hon).
Dung duong cong P/R/F1 theo conf cua Ultralytics (IoU 0.5), trung binh tren cac seed.

Chay:
    python -m src.validation.deploy_threshold --weights e2_s42 e2_s0 e2_s1 --imgsz 800 --tta
Ket qua: docs/results/threshold.md (+ .csv)
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from ..core.common import DOCS_DIR, PROJECT_ROOT, WEIGHTS_DIR

VAL_YAML = PROJECT_ROOT / "configs" / "data_v2c_resolved.yaml"
TEST_YAML = PROJECT_ROOT / "configs" / "data_v2a_resolved.yaml"


def curves(model, yaml, split, imgsz, tta, workers):
    m = model.val(data=str(yaml), split=split, imgsz=imgsz, augment=tta, device="0", workers=workers,
                  plots=False, verbose=False, batch=8,
                  project=str(PROJECT_ROOT / "outputs" / "threshold_val"), name="tmp", exist_ok=True)
    b = m.box
    return np.asarray(b.px), np.asarray(b.p_curve), np.asarray(b.r_curve), np.asarray(b.f1_curve)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["e2_s42", "e2_s0", "e2_s1"])
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--target-recall", type=float, default=0.90)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    V, T = [], []
    for w in args.weights:
        model = YOLO(str(WEIGHTS_DIR / f"{w}.pt"))
        V.append(curves(model, VAL_YAML, "val", args.imgsz, args.tta, args.workers))
        T.append(curves(model, TEST_YAML, "test", args.imgsz, args.tta, args.workers))
        print("xong", w, flush=True)
    px = V[0][0]
    # mang [seed, lop, conf]
    vp, vr, vf = (np.stack([v[i] for v in V]) for i in (1, 2, 3))
    tp_, tr, tf = (np.stack([t[i] for t in T]) for i in (1, 2, 3))

    f1_mean = vf.mean(axis=(0, 1))
    i_bal = int(np.argmax(f1_mean))
    nh_rec = vr[:, 1].mean(axis=0)  # recall 'no helmet' trung binh seed
    ok = np.where(nh_rec >= args.target_recall)[0]
    i_safe = int(ok.max()) if len(ok) else 0
    i_def = int(np.argmin(np.abs(px - 0.25)))

    rows = []
    for label, i in [("mac dinh 0.25", i_def), ("can bang (max F1 valid)", i_bal), (f"an toan (recall no helmet valid >= {args.target_recall:.2f})", i_safe)]:
        for split, P, R, F in [("valid", vp, vr, vf), ("test", tp_, tr, tf)]:
            row = {"muc_tieu": label, "conf": round(float(px[i]), 3), "split": split}
            for c, cn in [(0, "helmet"), (1, "nohelmet")]:
                for k, A in [("P", P), ("R", R), ("F1", F)]:
                    vals = A[:, c, i]
                    row[f"{k}_{cn}"] = round(float(vals.mean()), 3)
                    row[f"{k}_{cn}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 3)
            rows.append(row)

    out = DOCS_DIR / "results" / "threshold.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Nguong tin cay cho trien khai — {', '.join(args.weights)} (imgsz {args.imgsz}, TTA {'co' if args.tta else 'khong'})", "",
             "Chon tren valid v2c, test chi de bao cao. IoU 0.5. Gia tri = trung binh +- std tren cac seed.", "",
             "| muc tieu | conf | split | helmet P | helmet R | no helmet P | no helmet R | no helmet F1 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['muc_tieu']} | {r['conf']} | {r['split']} | {r['P_helmet']:.3f} | {r['R_helmet']:.3f} | "
                     f"{r['P_nohelmet']:.3f} +- {r['P_nohelmet_std']:.3f} | {r['R_nohelmet']:.3f} +- {r['R_nohelmet_std']:.3f} | {r['F1_nohelmet']:.3f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
