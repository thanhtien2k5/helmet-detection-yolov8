"""Ap dung cac sua nhan da duyet vao dataset (thuong la ban copy v2).

File corrections.csv gom cac dong:
    split,image,box_idx,action,new_class,x,y,w,h

action:
    set_class  doi lop cua box_idx sang new_class
    delete     xoa box_idx
    add        them box moi voi toa do chuan hoa x,y,w,h (tam + kich thuoc)

Chay thu truoc:
    python -m src.data.apply_corrections --corrections docs/audit/corrections.csv --dataset <v2> --dry-run
Ap dung that:
    python -m src.data.apply_corrections --corrections docs/audit/corrections.csv --dataset <v2>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from ..core.common import data_root, read_label_file, write_label_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corrections", required=True)
    ap.add_argument("--dataset", default=str(data_root()))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="ap dung lai du da tung ap dung cung file corrections")
    args = ap.parse_args()

    root = Path(args.dataset).expanduser().resolve()
    # Bao ve chong ap dung 2 lan (delete/set_class theo vi tri box se sai neu chay lai).
    sig = hashlib.sha256(Path(args.corrections).read_bytes()).hexdigest()
    marker = root / ".corrections.sha256"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == sig and not args.force:
        print(f"[apply_corrections] {root.name}: da ap dung dung file nay truoc do, bo qua (--force de chay lai)")
        return
    by_image: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with open(args.corrections, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not (row.get("split") and row.get("image")):
                continue
            by_image[(row["split"].strip(), row["image"].strip())].append(row)

    n_img = n_change = 0
    for (split, image), rows in by_image.items():
        lbl = root / split / "labels" / (Path(image).stem + ".txt")
        if not lbl.exists():
            print(f"[skip] khong thay nhan: {lbl}")
            continue
        boxes = read_label_file(lbl)
        original = list(boxes)
        deletes = set()
        adds = []
        for r in rows:
            action = (r.get("action") or "").strip().lower()
            if action == "set_class":
                idx = int(r["box_idx"])
                if 0 <= idx < len(boxes):
                    cls, x, y, w, h = boxes[idx]
                    boxes[idx] = (int(r["new_class"]), x, y, w, h)
                    n_change += 1
            elif action == "delete":
                idx = int(r["box_idx"])
                if 0 <= idx < len(boxes):
                    deletes.add(idx)
                    n_change += 1
            elif action == "add":
                adds.append((int(r["new_class"]), float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])))
                n_change += 1
        boxes = [b for i, b in enumerate(boxes) if i not in deletes] + adds
        if boxes != original and not args.dry_run:
            write_label_file(lbl, boxes)
        n_img += 1

    if not args.dry_run:
        marker.write_text(sig + "\n", encoding="utf-8")
    print(f"[apply_corrections] {n_change} thay doi tren {n_img} anh" + (" (dry-run, khong ghi)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
