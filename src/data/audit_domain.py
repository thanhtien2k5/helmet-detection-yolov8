"""Phat hien anh khong thuoc mien giao thong (chan dung, anh chan dung lam dep...).

Van de: dataset goc bi lan cac anh chan dung nguoi (khong phai nguoi di duong)
nhung duoc gan nhan "no helmet". Nhung anh nay:
  - lam metric lac quan (rat de doan dung),
  - day model hoc "dau tran = no helmet" thay vi "nguoi di xe khong doi mu",
  - chiem ty le lon trong tap test.

Script tinh cac dac trung don gian (dien tich box, mat do canh ngoai box,
so box, ty le khung) de dua ra danh sach ung vien, xuat contact sheet co
danh so de nguoi doc xac nhan bang mat.

Chay:
    python -m src.data.audit_domain
    python -m src.data.audit_domain --sheet-size 60

Sau khi xem sheet, ghi danh sach anh chan dung vao
docs/audit/portrait_images.csv (split,image) de loai khoi dataset v2.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from ..core.common import DOCS_DIR, SPLITS, data_root, ensure_dirs, read_label_file, split_pairs
from ..core.viz import draw_boxes, save_grid


def edge_density(im: Image.Image, boxes: list[tuple]) -> float:
    """Ty le pixel co gradient manh o vung NGOAI cac box (nen anh)."""
    g = np.asarray(im.convert("L").resize((160, 160)), dtype=np.float32)
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    mask = np.ones((160, 160), dtype=bool)
    for _, x, y, w, h in boxes:
        x1, x2 = int(max(0, (x - w / 2) * 160)), int(min(160, (x + w / 2) * 160))
        y1, y2 = int(max(0, (y - h / 2) * 160)), int(min(160, (y + h / 2) * 160))
        mask[y1:y2, x1:x2] = False
    if mask.sum() < 50:
        return 0.0
    return float((mag[mask] > 25).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(data_root()))
    ap.add_argument("--out", default=str(DOCS_DIR / "audit"))
    ap.add_argument("--sheet-size", type=int, default=60)
    args = ap.parse_args()

    ensure_dirs()
    root = Path(args.dataset).expanduser().resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in SPLITS:
        for img, lbl in split_pairs(split, root):
            boxes = read_label_file(lbl)
            with Image.open(img) as im:
                W, H = im.size
                density = edge_density(im, boxes)
            nh = [b for b in boxes if b[0] == 1]
            max_nh_area = max([b[3] * b[4] for b in nh], default=0.0)
            rows.append({
                "split": split,
                "image": img.name,
                "n_boxes": len(boxes),
                "n_nohelmet": len(nh),
                "max_nh_area": round(max_nh_area, 4),
                "aspect": round(W / H, 3),
                "edge_density": round(density, 4),
            })

    with open(out / "domain_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    candidates = [
        r for r in rows
        if r["n_nohelmet"] >= 1
        and r["max_nh_area"] >= 0.08
        and (r["edge_density"] < 0.06 or (r["n_boxes"] == 1 and r["max_nh_area"] >= 0.12))
    ]
    for i, r in enumerate(candidates, start=1):
        r["idx"] = i
    with open(out / "domain_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["idx"] + list(rows[0].keys()))
        w.writeheader()
        w.writerows(candidates)

    # Contact sheet co danh so de doi chieu voi domain_candidates.csv
    for start in range(0, len(candidates), args.sheet_size):
        chunk = candidates[start:start + args.sheet_size]
        images = []
        for r in chunk:
            p = root / r["split"] / "images" / r["image"]
            lbl = root / r["split"] / "labels" / (Path(r["image"]).stem + ".txt")
            with Image.open(p) as im:
                images.append(draw_boxes(im, read_label_file(lbl), width=2))
        sheet_no = start // args.sheet_size + 1
        save_grid(images, out / f"domain_sheet_{sheet_no:02d}.jpg", cols=10, cell=170)

    print(f"[audit_domain] {len(rows)} anh | ung vien: {len(candidates)}")
    print(f"[audit_domain] xem: {out / 'domain_candidates.csv'} va domain_sheet_*.jpg")


if __name__ == "__main__":
    main()
