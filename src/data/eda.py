"""Khao sat du lieu (EDA) va xuat bao cao + bieu do.

Chay:
    python -m src.data.eda
    python -m src.data.eda --dataset data/raw/helmet_dataset_clean --out docs/eda

Ket qua:
    docs/eda/dataset_stats.json
    docs/eda/*.png
    docs/eda/eda_report.md
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ..core.common import CLASS_NAMES, DOCS_DIR, SPLITS, data_root, ensure_dirs, read_label_file, split_pairs
from ..core.geom import size_bucket
from ..core.viz import draw_boxes, save_grid

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})


def collect(root: Path) -> dict:
    stats: dict = {"splits": {}, "boxes_per_class": {}, "area": defaultdict(list), "size_bucket": defaultdict(Counter), "resolutions": [], "boxes_per_image": []}
    for split in SPLITS:
        pairs = split_pairs(split, root)
        per_class = Counter()
        boxes = 0
        empty = 0
        for img_path, lbl_path in pairs:
            rows = read_label_file(lbl_path)
            if not rows:
                empty += 1
            boxes += len(rows)
            stats["boxes_per_image"].append(len(rows))
            for cls, x, y, w, h in rows:
                per_class[cls] += 1
                area = w * h
                stats["area"][cls].append(area)
                stats["size_bucket"][cls][size_bucket(area)] += 1
            try:
                with Image.open(img_path) as im:
                    stats["resolutions"].append((im.width, im.height, split))
            except Exception:
                pass
        stats["splits"][split] = {
            "images": len(pairs),
            "boxes": boxes,
            "empty_label_images": empty,
            "mean_boxes_per_image": round(boxes / max(1, len(pairs)), 3),
            "per_class": {CLASS_NAMES.get(k, str(k)): v for k, v in sorted(per_class.items())},
        }
        stats["boxes_per_class"][split] = {CLASS_NAMES.get(k, str(k)): v for k, v in sorted(per_class.items())}
    return stats


def plot_class_balance(stats: dict, out: Path) -> None:
    splits = list(SPLITS)
    helmet = [stats["boxes_per_class"][s].get("helmet", 0) for s in splits]
    nohelmet = [stats["boxes_per_class"][s].get("no helmet", 0) for s in splits]
    x = np.arange(len(splits))
    plt.figure(figsize=(6, 3.6))
    plt.bar(x - 0.2, helmet, 0.4, label="helmet", color="#2ca02c")
    plt.bar(x + 0.2, nohelmet, 0.4, label="no helmet", color="#d62728")
    for i, v in enumerate(helmet):
        plt.text(i - 0.2, v + 4, str(v), ha="center", fontsize=8)
    for i, v in enumerate(nohelmet):
        plt.text(i + 0.2, v + 4, str(v), ha="center", fontsize=8)
    plt.xticks(x, splits)
    plt.ylabel("boxes")
    plt.title("Box count per class and split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "class_balance.png")
    plt.close()


def plot_box_area(stats: dict, out: Path) -> None:
    plt.figure(figsize=(7, 3.8))
    bins = np.logspace(-4, 0, 40)
    for cls, color, name in [(0, "#2ca02c", "helmet"), (1, "#d62728", "no helmet")]:
        areas = np.array(stats["area"][cls])
        if len(areas):
            plt.hist(areas, bins=bins, alpha=0.55, label=f"{name} (n={len(areas)})", color=color)
    plt.axvline(0.01, color="black", ls="--", lw=1)
    plt.text(0.0105, plt.ylim()[1] * 0.9, "1% area", fontsize=8)
    plt.xscale("log")
    plt.xlabel("box area / image area (log scale)")
    plt.ylabel("boxes")
    plt.title("Box size distribution (small objects matter)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "box_area.png")
    plt.close()


def plot_resolutions(stats: dict, out: Path) -> None:
    res = stats["resolutions"]
    ws = np.array([r[0] for r in res])
    hs = np.array([r[1] for r in res])
    plt.figure(figsize=(5.2, 4.4))
    plt.scatter(ws, hs, s=12, alpha=0.6, c="#1f77b4")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("width (px, log)")
    plt.ylabel("height (px, log)")
    plt.title(f"Image resolutions (n={len(res)})")
    plt.tight_layout()
    plt.savefig(out / "resolutions.png")
    plt.close()


def plot_boxes_per_image(stats: dict, out: Path) -> None:
    counts = Counter(stats["boxes_per_image"])
    keys = sorted(counts)
    plt.figure(figsize=(6, 3.4))
    plt.bar(keys, [counts[k] for k in keys], color="#4c72b0")
    plt.xlabel("boxes per image")
    plt.ylabel("images")
    plt.title("Boxes per image (0 = background image)")
    plt.tight_layout()
    plt.savefig(out / "boxes_per_image.png")
    plt.close()


def sample_grid(root: Path, out: Path, n: int = 12) -> None:
    rng = random.Random(0)
    pairs = []
    for split in SPLITS:
        pairs.extend(split_pairs(split, root))
    rng.shuffle(pairs)
    images = []
    for img_path, lbl_path in pairs[:n]:
        rows = read_label_file(lbl_path)
        with Image.open(img_path) as im:
            images.append(draw_boxes(im, rows))
    save_grid(images, out / "samples_gt.jpg", cols=4, cell=360)


def write_report(stats: dict, out: Path) -> None:
    s = stats["splits"]
    total_imgs = sum(v["images"] for v in s.values())
    total_boxes = sum(v["boxes"] for v in s.values())
    helmet = sum(v["per_class"].get("helmet", 0) for v in s.values())
    nohelmet = sum(v["per_class"].get("no helmet", 0) for v in s.values())
    areas = np.array(stats["area"][0])
    all_areas = np.concatenate([np.array(stats["area"][0]), np.array(stats["area"][1])])
    tiny = (all_areas < 0.01).mean() * 100
    tiny_helmet = (areas < 0.01).mean() * 100 if len(areas) else 0
    ws = np.array([r[0] for r in stats["resolutions"]])
    hs = np.array([r[1] for r in stats["resolutions"]])
    lines = [
        "# Bao cao khao sat du lieu (EDA)",
        "",
        "## 1. Quy mo",
        "",
        f"- Tong so anh: **{total_imgs}** (train {s['train']['images']} / valid {s['valid']['images']} / test {s['test']['images']})",
        f"- Tong so box: **{total_boxes}** (helmet {helmet} / no helmet {nohelmet})",
        f"- Anh khong co nhan (background): train {s['train']['empty_label_images']}, valid {s['valid']['empty_label_images']}, test {s['test']['empty_label_images']}",
        f"- Trung binh box/anh: {np.mean(stats['boxes_per_image']):.2f}",
        "",
        "## 2. Mat can bang lop",
        "",
        f"- Ty le box helmet : no helmet = **{helmet} : {nohelmet}** ({(helmet / max(1, helmet + nohelmet)) * 100:.1f}% la helmet)",
        "- Lop helmet it box hon va kho hon (theo ket qua baseline), can luu y khi chon augmentation va nguong confidence.",
        "",
        "## 3. Kich thuoc vat the",
        "",
        f"- Trung vi dien tich box helmet: **{np.median(areas) * 100:.2f}%** dien tich anh" if len(areas) else "- Khong co box helmet",
        f"- Ty le box helmet co dien tich < 1%: **{tiny_helmet:.1f}%**",
        f"- Ty le toan bo box < 1%: **{tiny:.1f}%** -> bai toan vat the nho, can imgsz lon hon 640.",
        "",
        "## 4. Do phan giai anh",
        "",
        f"- Width: min {ws.min()} / median {int(np.median(ws))} / max {ws.max()}",
        f"- Height: min {hs.min()} / median {int(np.median(hs))} / max {hs.max()}",
        f"- Do phan giai rat da dang (xem bieu do resolutions.png); resize ve 640 lam mat chi tiet cua mu nho.",
        "",
        "## 5. Nhan xet so bo",
        "",
        "1. Dataset nho (duoi 1000 anh) nen moi thay doi ve chat luong nhan co tac dong lon hon viec doi kien truc.",
        "2. Nhieu anh khong nhan (background) giup giam false positive, nen giu lai.",
        "3. Can kiem tra trung lap giua cac split (xem `docs/audit/duplicates.csv`).",
        "4. Can ra soat nhan cac box nho va box o mep anh (xem `docs/audit/label_flags.csv`).",
        "",
        "## 6. Bieu do",
        "",
        "![class balance](class_balance.png)",
        "",
        "![box area](box_area.png)",
        "",
        "![resolutions](resolutions.png)",
        "",
        "![boxes per image](boxes_per_image.png)",
        "",
        "![samples](samples_gt.jpg)",
    ]
    (out / "eda_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(data_root()))
    ap.add_argument("--out", default=str(DOCS_DIR / "eda"))
    args = ap.parse_args()

    ensure_dirs()
    root = Path(args.dataset).expanduser().resolve()
    out = Path(args.out)
    if not out.is_absolute():
        out = Path.cwd() / out
    out.mkdir(parents=True, exist_ok=True)

    stats = collect(root)
    plot_class_balance(stats, out)
    plot_box_area(stats, out)
    plot_resolutions(stats, out)
    plot_boxes_per_image(stats, out)
    sample_grid(root, out)
    write_report(stats, out)

    serializable = {
        "splits": stats["splits"],
        "boxes_per_class": stats["boxes_per_class"],
        "size_bucket": {str(k): dict(v) for k, v in stats["size_bucket"].items()},
        "area_summary": {
            str(cls): {
                "n": len(vals),
                "median": float(np.median(vals)) if vals else None,
                "p25": float(np.percentile(vals, 25)) if vals else None,
                "p75": float(np.percentile(vals, 75)) if vals else None,
                "tiny_share": float(np.mean(np.array(vals) < 0.01)) if vals else None,
            }
            for cls, vals in stats["area"].items()
        },
        "resolutions": {
            "count": len(stats["resolutions"]),
            "width": {"min": int(np.min([r[0] for r in stats["resolutions"]])), "median": int(np.median([r[0] for r in stats["resolutions"]])), "max": int(np.max([r[0] for r in stats["resolutions"]]))},
            "height": {"min": int(np.min([r[1] for r in stats["resolutions"]])), "median": int(np.median([r[1] for r in stats["resolutions"]])), "max": int(np.max([r[1] for r in stats["resolutions"]]))},
        },
    }
    (out / "dataset_stats.json").write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eda] bao cao: {out / 'eda_report.md'}")
    print(f"[eda] stats : {out / 'dataset_stats.json'}")


if __name__ == "__main__":
    main()
