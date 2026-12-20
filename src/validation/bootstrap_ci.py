"""Khoang tin cay bootstrap cho mAP tren tap test (75 anh) va so sanh cap E2 voi E0.

Du doan moi anh mot lan (conf 0.001), roi lay mau lai 75 anh co hoan lai B lan. Moi lan tinh mAP50-95 cua
tung mo hinh tren CUNG bo anh (bootstrap cap), nen khoang tin cay cua hieu so khong bi phong dai.
Nhom nhieu seed: lay trung binh mAP cua cac seed trong moi lan lay mau.

Chay:
    python -m src.validation.bootstrap_ci --a e2_s42:800:tta e2_s0:800:tta e2_s1:800:tta --b e0_s42:640 e0_s0:640 e0_s1:640
Ket qua: docs/results/bootstrap.md (+ .json)
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from ..core.common import DOCS_DIR, PROCESSED_DATA_DIR, WEIGHTS_DIR

TEST_DIR = PROCESSED_DATA_DIR / "helmet_dataset_v2a" / "test"
IOUV = np.linspace(0.5, 0.95, 10)


def load_gt():
    gts = []
    for ip in sorted((TEST_DIR / "images").glob("*.jpg")):
        img = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        lp = TEST_DIR / "labels" / (ip.stem + ".txt")
        rows = [list(map(float, ln.split())) for ln in lp.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 5] if lp.exists() else []
        a = np.array(rows, dtype=np.float64).reshape(-1, 5)
        cls = a[:, 0].astype(int)
        xyxy = np.stack([(a[:, 1] - a[:, 3] / 2) * w, (a[:, 2] - a[:, 4] / 2) * h,
                         (a[:, 1] + a[:, 3] / 2) * w, (a[:, 2] + a[:, 4] / 2) * h], 1) if len(a) else np.zeros((0, 4))
        gts.append((ip, cls, xyxy))
    return gts


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def per_image_stats(spec: str, gts, device: str):
    """Tra ve list theo anh: (tp[N,10], conf[N], pred_cls[N], target_cls[M])."""
    from ultralytics import YOLO
    try:
        from ultralytics.utils.metrics import _match_iou
    except ImportError:  # ban ultralytics cu
        from ultralytics.engine.validator import _match_iou

    parts = spec.split(":")
    wname, imgsz, tta = parts[0], int(parts[1]), len(parts) > 2 and parts[2] == "tta"
    model = YOLO(str(WEIGHTS_DIR / f"{wname}.pt"))
    out = []
    for ip, gcls, gxyxy in gts:
        img = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_COLOR)
        r = model.predict(img, imgsz=imgsz, augment=tta, conf=0.001, iou=0.7, max_det=300, device=device,
                          half=device != "cpu", verbose=False)[0]
        b = r.boxes
        pxy = b.xyxy.cpu().numpy().astype(np.float64)
        pconf = b.conf.cpu().numpy()
        pcls = b.cls.cpu().numpy().astype(int)
        order = np.argsort(-pconf)
        pxy, pconf, pcls = pxy[order], pconf[order], pcls[order]
        iou = iou_matrix(gxyxy, pxy) * (gcls[:, None] == pcls[None, :])
        tp = _match_iou(iou, IOUV) if len(pxy) else np.zeros((0, 10), bool)
        out.append((tp.astype(bool), pconf, pcls, gcls))
    return out


def map_of(stats, idx) -> tuple[float, float, float]:
    from ultralytics.utils.metrics import ap_per_class

    tp = np.concatenate([stats[i][0] for i in idx])
    conf = np.concatenate([stats[i][1] for i in idx])
    pc = np.concatenate([stats[i][2] for i in idx])
    tc = np.concatenate([stats[i][3] for i in idx])
    if len(tc) == 0:
        return float("nan"), float("nan"), float("nan")
    res = ap_per_class(tp, conf, pc, tc)
    ap = res[5]  # [nc, 10]
    return float(ap.mean()), float(ap[:, 0].mean()), float(np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, help="nhom A (cau hinh cuoi)")
    ap.add_argument("--b", nargs="+", required=True, help="nhom B (baseline)")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    gts = load_gt()
    n = len(gts)
    S = {spec: per_image_stats(spec, gts, args.device) for spec in args.a + args.b}
    full = {spec: map_of(S[spec], range(n))[0] for spec in S}
    for k, v in full.items():
        print(f"{k:16s} mAP50-95 toan bo test = {v:.4f}")

    rng = np.random.default_rng(0)
    boot = {spec: [] for spec in S}
    for _ in range(args.B):
        idx = rng.integers(0, n, n)
        for spec in S:
            boot[spec].append(map_of(S[spec], idx)[0])
    boot = {k: np.array(v) for k, v in boot.items()}
    A = np.mean([boot[s] for s in args.a], axis=0)
    Bm = np.mean([boot[s] for s in args.b], axis=0)
    D = A - Bm
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    res = {"n_images": n, "B": args.B, "full": full,
           "per_model_ci": {k: ci(v) for k, v in boot.items()},
           "A": {"specs": args.a, "mean_full": float(np.mean([full[s] for s in args.a])), "ci": ci(A)},
           "B_group": {"specs": args.b, "mean_full": float(np.mean([full[s] for s in args.b])), "ci": ci(Bm)},
           "diff": {"mean_full": float(np.mean([full[s] for s in args.a]) - np.mean([full[s] for s in args.b])),
                    "ci": ci(D), "p_le_0": float((D <= 0).mean())}}
    out = DOCS_DIR / "results" / "bootstrap.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = [f"# Bootstrap tren tap test ({n} anh, B = {args.B}, lay mau theo anh, cap)", "",
         "| mo hinh | mAP50-95 (toan bo test) | KTC 95% |", "|---|---|---|"]
    for k in S:
        c = res["per_model_ci"][k]
        L.append(f"| {k} | {full[k]:.4f} | [{c[0]:.4f}, {c[1]:.4f}] |")
    L += ["", f"- Nhom A ({', '.join(args.a)}): TB {res['A']['mean_full']:.4f}, KTC 95% [{res['A']['ci'][0]:.4f}, {res['A']['ci'][1]:.4f}]",
          f"- Nhom B ({', '.join(args.b)}): TB {res['B_group']['mean_full']:.4f}, KTC 95% [{res['B_group']['ci'][0]:.4f}, {res['B_group']['ci'][1]:.4f}]",
          f"- **Hieu A − B: {res['diff']['mean_full']:+.4f}, KTC 95% [{res['diff']['ci'][0]:+.4f}, {res['diff']['ci'][1]:+.4f}], "
          f"ty le lan lay mau A <= B: {res['diff']['p_le_0']:.3f}**",
          "", "Ghi chu: mAP tinh bang du doan tung anh (letterbox), co the lech nhe so voi model.val (rect batch)."]
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
