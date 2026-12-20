"""Tao file data yaml co duong dan tuyet doi va (tuy chon) dung dataset v2.

Vi sao can script nay: Ultralytics resolve duong dan tuong doi theo
settings.datasets_dir, rat de sai giua may ca nhan va Colab. Script nay
ghi thang duong dan tuyet doi vao yaml, dam bao train/eval dung cung mot
tap du lieu.

Vi du:
    python -m src.data.prepare_data
    python -m src.data.prepare_data --dataset data/raw/helmet_dataset_clean \
        --out configs/data_v1_resolved.yaml

    # Dung dataset v2: bo cac anh trung lap va (tuy chon) gop du lieu ngoai
    python -m src.data.prepare_data --build-v2 data/processed/helmet_dataset_v2a \
        --drop-csv docs/audit/drop_list.csv
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from ..core.common import CLASS_NAMES, SPLITS, dump_yaml, image_files, data_root


def resolve_yaml(dataset: Path, out: Path) -> dict:
    info = {"path": str(dataset), "train": "train/images", "val": "valid/images", "test": "test/images", "nc": 2, "names": CLASS_NAMES}
    dump_yaml(info, out)
    counts = {s: len(image_files(s, dataset)) for s in SPLITS}
    print(f"[prepare_data] dataset = {dataset}")
    print(f"[prepare_data] images   = {counts}")
    print(f"[prepare_data] yaml     = {out}")
    return info


def _images_dir(path: str | Path) -> Path:
    """Nhan thu muc split (vd .../train) hoac .../images; tra ve thu muc images."""
    p = Path(path).expanduser().resolve()
    if p.name == "images" and p.is_dir():
        return p
    if (p / "images").is_dir():
        return p / "images"
    raise SystemExit(f"Khong thay thu muc images trong {p} (truyen .../train hoac .../train/images)")


def resolve_combo_yaml(train: str, val: str, test: str, out: Path) -> dict:
    """Tao yaml ghep split tu cac dataset khac nhau (vd v2c = train v2a + valid v2b).

    Ultralytics chap nhan duong dan tuyet doi cho tung split; khong can copy anh.
    """
    info = {
        "train": str(_images_dir(train)),
        "val": str(_images_dir(val)),
        "test": str(_images_dir(test)),
        "nc": 2,
        "names": CLASS_NAMES,
    }
    dump_yaml(info, out)
    print(f"[prepare_data] combo  : train={info['train']}")
    print(f"[prepare_data]          val={info['val']}")
    print(f"[prepare_data]          test={info['test']}")
    print(f"[prepare_data] yaml   = {out}")
    return info


def read_drop_list(path: Path) -> set[tuple[str, str]]:
    """Doc drop_list.csv: cot split,image."""
    drops: set[tuple[str, str]] = set()
    if not path or not path.exists():
        return drops
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split = (row.get("split") or "").strip()
            image = (row.get("image") or "").strip()
            if split and image:
                drops.add((split, image))
    return drops


def build_v2(
    dataset: Path,
    out: Path,
    drop_csvs: list[Path],
    drop_test_csvs: list[Path] | None = None,
    externals: list[Path] | None = None,
) -> None:
    """Dung dataset v2 tu dataset goc.

    drop_csvs:        anh bi loai o moi split (vi du: anh trung lap).
    drop_test_csvs:   anh chi bi loai o split test (vi du: anh chan dung ngoai mien).
    externals:        thu muc du lieu ngoai gop vao train.
    """
    drops: set[tuple[str, str]] = set()
    for p in drop_csvs:
        drops |= read_drop_list(p)
    test_drops: set[tuple[str, str]] = set()
    for p in drop_test_csvs or []:
        test_drops |= read_drop_list(p)

    if out.exists():
        shutil.rmtree(out)
    stats = {}
    for split in SPLITS:
        img_dir = out / split / "images"
        lbl_dir = out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        kept = 0
        for img in image_files(split, dataset):
            if (split, img.name) in drops:
                continue
            if split == "test" and (split, img.name) in test_drops:
                continue
            shutil.copy2(img, img_dir / img.name)
            lbl = dataset / split / "labels" / (img.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, lbl_dir / lbl.name)
            kept += 1
        stats[split] = kept
    externals = externals or []

    # Gop du lieu ngoai vao train (anh + nhan phai cung dinh dang 2 lop)
    ext_added = 0
    for ext in externals:
        ext = ext.expanduser().resolve()
        if not ext.exists():
            print(f"[prepare_data] BO QUA external khong ton tai: {ext}")
            continue
        prefix = f"ext_{ext.name}_"
        candidates = list(ext.rglob("*.jpg")) + list(ext.rglob("*.jpeg")) + list(ext.rglob("*.png"))
        for img in candidates:
            if "labels" in img.parts:
                continue
            label = img.with_suffix(".txt")
            if not label.exists():
                label = img.parent.parent / "labels" / (img.stem + ".txt")
            if not label.exists():
                continue
            new_stem = prefix + img.stem
            shutil.copy2(img, out / "train" / "images" / (new_stem + img.suffix))
            shutil.copy2(label, out / "train" / "labels" / (new_stem + ".txt"))
            ext_added += 1
    stats["train"] += ext_added

    print(f"[prepare_data] dataset v2 = {out}")
    print(f"[prepare_data] da bo {len(drops)} anh theo drop_list")
    print(f"[prepare_data] them {ext_added} anh external vao train")
    print(f"[prepare_data] images = {stats}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(data_root()), help="thu muc dataset goc")
    ap.add_argument("--out", default="configs/data_v1_resolved.yaml", help="file yaml can ghi")
    ap.add_argument("--build-v2", default=None, help="thu muc dataset v2 can tao")
    ap.add_argument("--drop-csv", action="append", default=[], help="csv cac anh can loai o moi split (split,image); lap lai duoc")
    ap.add_argument("--drop-csv-test", action="append", default=[], help="csv cac anh chi loai o split test; lap lai duoc")
    ap.add_argument("--external", action="append", default=[], help="thu muc du lieu ngoai (lap lai duoc)")
    ap.add_argument("--train-from", default=None, help="thu muc split train (vd .../data/processed/helmet_dataset_v2a/train)")
    ap.add_argument("--val-from", default=None, help="thu muc split valid (vd .../data/processed/helmet_dataset_v2b/valid)")
    ap.add_argument("--test-from", default=None, help="thu muc split test (vd .../data/processed/helmet_dataset_v2a/test)")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = Path.cwd() / out

    # Che do ghep split: --train-from X --val-from Y --test-from Z --out ...
    if args.train_from or args.val_from or args.test_from:
        if not (args.train_from and args.val_from and args.test_from):
            raise SystemExit("Can du ca --train-from, --val-from, --test-from")
        resolve_combo_yaml(args.train_from, args.val_from, args.test_from, out)
        return

    dataset = Path(args.dataset).expanduser().resolve()
    if args.build_v2:
        build_v2(
            dataset,
            Path(args.build_v2).expanduser().resolve(),
            [Path(p) for p in args.drop_csv],
            [Path(p) for p in args.drop_csv_test],
            [Path(p) for p in args.external],
        )
        dataset = Path(args.build_v2).expanduser().resolve()

    out = Path(args.out)
    if not out.is_absolute():
        out = Path.cwd() / out
    resolve_yaml(dataset, out)


if __name__ == "__main__":
    main()
