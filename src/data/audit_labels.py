"""Ra soat nhan: phat hien box nho, box mep anh, box trung nhau, xung dot lop.

Muc dich: chi ra nhung anh CAN XEM LAI BANG MAT, khong tu dong sua nhan.
Moi ca nghi van duoc xuat kem contact sheet de ra quyet dinh nhanh.

Chay:
    python -m src.data.audit_labels
    python -m src.data.audit_labels --top-images 120

Ket qua:
    docs/audit/label_flags.csv       (tung box bi gan co)
    docs/audit/review_targets.csv    (anh uu tien ra soat)
    docs/audit/sheet_*.jpg           (contact sheet theo loai co)
    docs/audit/audit_report.md
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from ..core.common import CLASS_NAMES, DOCS_DIR, SPLITS, data_root, ensure_dirs, read_label_file, split_pairs
from ..core.geom import iou_xywhn, size_bucket, touches_border
from ..core.viz import crop_box, tile_crops

PRIORITY = {"class_conflict": 5, "dup_box": 4, "edge": 3, "tiny": 2, "aspect": 1}
MAX_SHEET_ITEMS = 80


def audit(root: Path) -> tuple[list[dict], dict[str, list]]:
    flags: list[dict] = []
    crops: dict[str, list] = defaultdict(list)
    for split in SPLITS:
        for img_path, lbl_path in split_pairs(split, root):
            rows = read_label_file(lbl_path)
            if not rows:
                continue
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                for idx, (cls, x, y, w, h) in enumerate(rows):
                    area = w * h
                    box_flags: list[str] = []
                    if area < 0.003:
                        box_flags.append("tiny")
                    elif area < 0.01:
                        box_flags.append("tiny")
                    if touches_border(x, y, w, h, margin=0.015):
                        box_flags.append("edge")
                    if w > 0 and h > 0 and (w / h > 6 or h / w > 6):
                        box_flags.append("aspect")
                    for jdx, (cls2, x2, y2, w2, h2) in enumerate(rows):
                        if jdx == idx:
                            continue
                        ov = iou_xywhn((x, y, w, h), (x2, y2, w2, h2))
                        if cls2 != cls and ov > 0.5:
                            box_flags.append("class_conflict")
                        elif cls2 == cls and ov > 0.75:
                            box_flags.append("dup_box")
                    for flag in dict.fromkeys(box_flags):
                        flags.append({
                            "split": split,
                            "image": img_path.name,
                            "box_idx": idx,
                            "class": CLASS_NAMES.get(cls, str(cls)),
                            "flag": flag,
                            "area": round(area, 5),
                            "w": round(w, 4),
                            "h": round(h, 4),
                            "cx": round(x, 4),
                            "cy": round(y, 4),
                            "priority": PRIORITY[flag],
                        })
                        if len(crops[flag]) < MAX_SHEET_ITEMS:
                            crops[flag].append((crop_box(im, x, y, w, h), cls, f"{img_path.stem[:12]} #{idx}"))
    return flags, crops


def write_outputs(flags: list[dict], crops: dict[str, list], out: Path, top_images: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "label_flags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "image", "box_idx", "class", "flag", "area", "w", "h", "cx", "cy", "priority"])
        w.writeheader()
        w.writerows(sorted(flags, key=lambda r: -r["priority"]))

    for flag, items in crops.items():
        if items:
            tile_crops(items, cols=10, cell=140).save(out / f"sheet_{flag}.jpg", quality=88)

    by_image: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in flags:
        by_image[(r["split"], r["image"])].append(r)
    targets = []
    for (split, image), rows in by_image.items():
        kinds = Counter(r["flag"] for r in rows)
        targets.append({
            "split": split,
            "image": image,
            "n_flags": len(rows),
            "flags": "|".join(sorted(kinds)),
            "score": sum(r["priority"] for r in rows),
        })
    targets.sort(key=lambda r: (-r["score"], -r["n_flags"]))
    targets = targets[:top_images]
    with open(out / "review_targets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "image", "n_flags", "flags", "score"])
        w.writeheader()
        w.writerows(targets)

    counts = Counter(r["flag"] for r in flags)
    per_class = Counter(r["class"] for r in flags)
    lines = [
        "# Bao cao ra soat nhan",
        "",
        f"- Tong so co: **{len(flags)}** tren **{len(by_image)}** anh.",
        f"- Co theo loai: " + ", ".join(f"{k} {v}" for k, v in counts.most_common()),
        f"- Co theo lop: " + ", ".join(f"{k} {v}" for k, v in per_class.most_common()),
        "",
        "## Cach doc co",
        "",
        "- `class_conflict`: hai box khac lop chong nhau > 50% -> gan nhu chac chan mot trong hai sai.",
        "- `dup_box`: hai box cung lop trung nhau > 75% -> kha nang nhan trung.",
        "- `edge`: box sat mep anh -> vat the bi cat, kho danh gia, de gay false positive.",
        "- `tiny`: dien tich < 1% anh -> kho nhin, can xac nhan con la mu that khong.",
        "- `aspect`: ty le w/h bat thuong (> 6) -> co the la box ve sai.",
        "",
        "## File can xem",
        "",
        "- `review_targets.csv`: danh sach anh uu tien (diem cao = nhieu co nang).",
        "- `sheet_*.jpg`: contact sheet crop tung box theo loai co.",
        "- `label_flags.csv`: chi tiet tung box.",
        "",
        "## Quy trinh sua nhan",
        "",
        "1. Mo `review_targets.csv`, xem anh goc trong dataset.",
        "2. Ghi ket luan vao `docs/audit/corrections.csv` theo mau:",
        "",
        "```",
        "split,image,box_idx,action,new_class,x,y,w,h",
        "test,169_jpg.rf.3a9e7e9a9d2a3a28bc9d1258a9eead1b.jpg,1,set_class,0,,,,",
        "test,145_jpg.rf.b0d697018285d2bf186b1096a6595054.jpg,,add,0,0.05,0.20,0.10,0.14",
        "valid,xxx.jpg,2,delete,,,,,",
        "```",
        "",
        "3. Chay `python -m src.data.apply_corrections --corrections docs/audit/corrections.csv --dataset <dataset_v2>`.",
        "",
        "Luu y: chi sua khi chac chan. Neu khong chac, ghi vao cot ghi chu trong bao cao thay vi sua.",
    ]
    (out / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(data_root()))
    ap.add_argument("--out", default=str(DOCS_DIR / "audit"))
    ap.add_argument("--top-images", type=int, default=120)
    args = ap.parse_args()

    ensure_dirs()
    root = Path(args.dataset).expanduser().resolve()
    out = Path(args.out)
    if not out.is_absolute():
        out = Path.cwd() / out
    flags, crops = audit(root)
    write_outputs(flags, crops, out, args.top_images)
    print(f"[audit] {len(flags)} co tren {len({(f['split'], f['image']) for f in flags})} anh")
    print(f"[audit] xem: {out / 'audit_report.md'}")


if __name__ == "__main__":
    main()
