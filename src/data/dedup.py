"""Tim anh trung lap / gan trung lap va de xuat danh sach loai bo.

Vi sao quan trong: dataset lay tu frame video nen co nhieu anh gan giong nhau
nam o cac split khac nhau -> metric bi lac quan, giang vien co the hoi.

Thuat toan 2 buoc de tranh "dinh chuoi" cua hash:
  1. dHash 64-bit, chi lay cap co khoang cach Hamming <= threshold lam ung vien.
  2. Xac minh tung cap ung vien bang so sanh pixel (anh xam 32x32) va ty le khung:
     chi gop nhom khi hai anh thuc su gan nhu trung nhau.
  3. Uu tien giu anh o test, sau do valid, cuoi cung train.
     KHONG BAO GIO de xuat xoa anh trong test (giu tap test goc lam chuan).

Chay:
    python -m src.data.dedup --threshold 4 --pixel-tol 12
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image

from ..core.common import DOCS_DIR, SPLITS, data_root, ensure_dirs, image_files


def fingerprint(path: Path) -> tuple[int, list[int], float]:
    """Tra ve (dHash 64-bit, vector xam 32x32, ty le rong/cao)."""
    with Image.open(path) as im:
        im = im.convert("L")
        w, h = im.size
        small = im.resize((33, 8), Image.BILINEAR)
        px = list(small.getdata())
        bits = 0
        for row in range(8):
            for col in range(8):
                left = px[row * 33 + col]
                right = px[row * 33 + col + 1]
                bits = (bits << 1) | (1 if left > right else 0)
        vec = list(im.resize((32, 32), Image.BILINEAR).getdata())
    return bits, vec, w / max(1, h)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def pixel_diff(a: list[int], b: list[int]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(data_root()))
    ap.add_argument("--threshold", type=int, default=4, help="nguong Hamming cho cap ung vien")
    ap.add_argument("--pixel-tol", type=float, default=12.0, help="chenh lech pixel trung binh toi da (0-255)")
    args = ap.parse_args()

    ensure_dirs()
    root = Path(args.dataset).expanduser().resolve()
    items: list[dict] = []
    for split in SPLITS:
        for img in image_files(split, root):
            try:
                bits, vec, ratio = fingerprint(img)
            except Exception:
                continue
            items.append({"split": split, "image": img.name, "path": img, "hash": bits, "vec": vec, "ratio": ratio})

    n = len(items)
    uf = UnionFind(n)
    verified_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if hamming(items[i]["hash"], items[j]["hash"]) > args.threshold:
                continue
            r1, r2 = items[i]["ratio"], items[j]["ratio"]
            if not (0.9 <= r1 / r2 <= 1.1):
                continue
            if pixel_diff(items[i]["vec"], items[j]["vec"]) <= args.pixel_tol:
                uf.union(i, j)
                verified_pairs += 1

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    groups = {k: v for k, v in groups.items() if len(v) > 1}

    # Uu tien: test (khong bao gio xoa) > train (giu du lieu train) > valid.
    # Ly do: neu cung mot anh nam o train va valid thi chi can xoa o valid
    # de chan ro ri, con train van duoc giu de khong mat du lieu hoc.
    priority = {"test": 0, "train": 1, "valid": 2}
    audit_rows, drop_rows = [], []
    for gid, (_, idxs) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1])), start=1):
        members = sorted((items[i] for i in idxs), key=lambda d: (priority[d["split"]], d["image"]))
        keep = members[0]
        splits_in_group = {m["split"] for m in members}
        for m in members:
            # Khong bao gio xoa anh trong test: giu tap test goc lam chuan so sanh
            if m["split"] == "test" or m is keep:
                action = "keep"
            else:
                action = "drop"
            audit_rows.append({
                "group": gid,
                "members": len(members),
                "cross_split": int(len(splits_in_group) > 1),
                "split": m["split"],
                "image": m["image"],
                "action": action,
                "kept_image": keep["image"],
                "kept_split": keep["split"],
            })
            if action == "drop":
                drop_rows.append({"split": m["split"], "image": m["image"], "reason": f"duplicate_group_{gid}_kept_{keep['split']}/{keep['image']}"})

    audit_csv = DOCS_DIR / "audit" / "duplicates.csv"
    drop_csv = DOCS_DIR / "audit" / "drop_list.csv"
    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "members", "cross_split", "split", "image", "action", "kept_image", "kept_split"])
        w.writeheader()
        w.writerows(audit_rows)
    with open(drop_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "image", "reason"])
        w.writeheader()
        w.writerows(drop_rows)

    cross_groups = len({r["group"] for r in audit_rows if r["cross_split"]})
    per_split = defaultdict(int)
    for r in drop_rows:
        per_split[r["split"]] += 1
    print(f"[dedup] anh: {n} | cap da xac minh: {verified_pairs} | nhom trung: {len(groups)} | nhom cross-split: {cross_groups}")
    print(f"[dedup] de xuat loai bo: {dict(per_split)} (khong xoa anh test)")
    print(f"[dedup] chi tiet: {audit_csv}")
    print(f"[dedup] drop list: {drop_csv}")


if __name__ == "__main__":
    main()
