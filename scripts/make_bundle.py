"""Dong goi project thanh 1 file zip de upload len Google Drive / Colab.

Zip se chua thu muc goc `helmet_project/` gom: src, configs, notebooks, docs,
README, requirements va thu muc data/ (raw: v1, processed: v2a, v2b).

Chay:
    python scripts/make_bundle.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "helmet_colab.zip"

INCLUDE_DIRS = ["src", "scripts", "configs", "notebooks", "docs", "data"]
INCLUDE_FILES = ["README.md", "requirements.txt"]
# Giu lai ket qua thi nghiem da co de khong mat khi mo phien Colab moi.
# Notebook se gop (merge) file nay voi ban tren Drive backup luc khoi phuc.
STATE_FILES = ["results/experiments.csv", "weights/e0_s42.pt", "weights/e2_s42.pt",
               "weights/e11_yolo11s_s42.pt", "weights/e2_s0.pt", "weights/e2_s1.pt", "weights/e0_s0.pt", "weights/e0_s1.pt"]  # ngay 3 (chi them neu co)  # e2: cau hinh thang ngay 1-2, can cho ngay 3;  # e0_s42.pt: weights baseline cho E6/so sanh
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", "eval", "results", "derived"}  # derived = anh bien dang cho robustness (~230 MB), sinh lai duoc
SKIP_SUFFIXES = {".pyc", ".pyo"}
SKIP_NAMES = {"experiments.csv"}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in INCLUDE_FILES:
            src = ROOT / name
            if src.exists():
                zf.write(src, f"helmet_project/{name}")
                count += 1
        for d in INCLUDE_DIRS:
            base = ROOT / d
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_dir():
                    continue
                rel = p.relative_to(ROOT)
                if any(part in SKIP_PARTS for part in rel.parts):
                    continue
                if p.suffix in SKIP_SUFFIXES or p.name in SKIP_NAMES or p.name.startswith("~$"):  # ~$ = file khoa cua Word/PowerPoint
                    continue
                if p.name.startswith("data_") and p.name.endswith("_resolved.yaml"):
                    continue  # duong dan tuyet doi, se tao lai tren Colab
                zf.write(p, f"helmet_project/{rel.as_posix()}")
                count += 1
        for name in STATE_FILES:
            src = ROOT / name
            if src.exists():
                zf.write(src, f"helmet_project/{name}")
                count += 1
    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"[bundle] {OUT} ({size_mb:.1f} MB, {count} files)")


if __name__ == "__main__":
    main()
