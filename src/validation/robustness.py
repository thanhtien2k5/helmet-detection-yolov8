"""Do do ben cua mo hinh khi anh dau vao xau (mo, toi, choi, nhieu, nen JPEG, suong mu, do phan giai thap, o xa).

Tao ban sao tap test (75 anh) bi bien dang o 3 muc do, roi danh gia mAP tren tung ban.
Nhan giu nguyen (rieng 'far' co thu nho anh tren nen xam nen nhan duoc bien doi theo).
Bien dang co dinh (seed 0) de moi mo hinh duoc danh gia tren cung bo anh.

Chay:
    python -m src.validation.robustness --models e2_s42:800:tta e2_s0:800:tta e2_s1:800:tta e2_s42:800 e0_s42:640 --workers 0
Ket qua: docs/results/robustness.csv (+ .md), anh minh hoa docs/results/robustness_examples.jpg
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

from ..core.common import DOCS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, WEIGHTS_DIR

TEST_DIR = PROCESSED_DATA_DIR / "helmet_dataset_v2a" / "test"
OUT_ROOT = PROJECT_ROOT / "data" / "derived" / "robustness_v2a_test"
CSV_PATH = DOCS_DIR / "results" / "robustness.csv"

# ten: (mo ta, [tham so muc 1, 2, 3])
CORRUPTIONS = {
    "gauss_blur": ("mo Gauss (sigma)", [1.0, 2.0, 3.5]),
    "motion_blur": ("mo chuyen dong (do dai kernel, px)", [7, 13, 21]),
    "dark": ("thieu sang (he so do sang)", [0.6, 0.4, 0.25]),
    "overexposed": ("choi sang (he so tuong phan)", [1.4, 1.8, 2.3]),
    "noise": ("nhieu Gauss (std/255)", [10, 20, 35]),
    "jpeg": ("nen JPEG (chat luong)", [30, 15, 7]),
    "fog": ("suong mu / mu (ty le pha trang)", [0.3, 0.5, 0.65]),
    "low_res": ("camera do phan giai thap (ty le thu nho roi phong lai)", [0.5, 0.33, 0.25]),
    "far": ("nguoi o xa (thu nho anh tren nen xam)", [0.75, 0.5, 0.35]),
}


def imread(p: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(p: Path, img: np.ndarray, quality: int = 95) -> None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    buf.tofile(str(p))


def apply(name: str, v, img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Tra ve (anh, ty le thu nho cho nhan; 1.0 neu khong doi hinh hoc)."""
    f = img.astype(np.float32)
    if name == "gauss_blur":
        return cv2.GaussianBlur(img, (0, 0), v), 1.0
    if name == "motion_blur":
        k = np.zeros((v, v), np.float32)
        k[v // 2, :] = 1.0 / v
        return cv2.filter2D(img, -1, k), 1.0
    if name == "dark":
        # giam sang + gamma (toi khong tuyen tinh nhu anh dem)
        out = 255.0 * (f / 255.0) ** 1.3 * v
        return np.clip(out, 0, 255).astype(np.uint8), 1.0
    if name == "overexposed":
        out = f * v + 30.0 * (v - 1)
        return np.clip(out, 0, 255).astype(np.uint8), 1.0
    if name == "noise":
        return np.clip(f + rng.normal(0, v, f.shape), 0, 255).astype(np.uint8), 1.0
    if name == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(v)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR), 1.0
    if name == "fog":
        return np.clip(f * (1 - v) + 235.0 * v, 0, 255).astype(np.uint8), 1.0
    if name == "low_res":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, int(w * v)), max(1, int(h * v))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), 1.0
    if name == "far":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, int(w * v)), max(1, int(h * v))), interpolation=cv2.INTER_AREA)
        canvas = np.full_like(img, 114)
        y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
        canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
        return canvas, float(v)
    raise ValueError(name)


def far_labels(lines: list[str], s: float) -> list[str]:
    out = []
    for ln in lines:
        p = ln.split()
        if len(p) != 5:
            continue
        c, x, y, bw, bh = p[0], *map(float, p[1:])
        out.append(f"{c} {0.5 + (x - 0.5) * s:.6f} {0.5 + (y - 0.5) * s:.6f} {bw * s:.6f} {bh * s:.6f}")
    return out


def build_sets() -> list[tuple[str, str, int, Path]]:
    """Tao (neu chua co) cac ban sao bien dang; tra ve [(ten_set, corruption, level, yaml)]."""
    imgs = sorted((TEST_DIR / "images").glob("*.jpg"))
    sets = [("clean", "clean", 0, None)]
    for name, (_, levels) in CORRUPTIONS.items():
        for lvl, v in enumerate(levels, 1):
            sets.append((f"{name}_{lvl}", name, lvl, v))
    out = []
    for set_name, name, lvl, v in sets:
        d = OUT_ROOT / set_name
        yml = d / "data.yaml"
        if not yml.exists():
            if d.exists():
                shutil.rmtree(d)
            (d / "images").mkdir(parents=True)
            (d / "labels").mkdir(parents=True)
            rng = np.random.default_rng(0)
            for ip in imgs:
                lp = TEST_DIR / "labels" / (ip.stem + ".txt")
                lines = lp.read_text(encoding="utf-8").splitlines() if lp.exists() else []
                img = imread(ip)
                if name == "clean":
                    shutil.copy2(ip, d / "images" / ip.name)
                else:
                    img2, s = apply(name, v, img, rng)
                    if s != 1.0:
                        lines = far_labels(lines, s)
                    imwrite(d / "images" / ip.name, img2)
                (d / "labels" / (ip.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            p = (d / "images").as_posix()
            yml.write_text(f"train: {p}\nval: {p}\ntest: {p}\nnc: 2\nnames:\n  0: helmet\n  1: no helmet\n", encoding="utf-8")
        out.append((set_name, name, lvl, yml))
    return out


def examples_grid(path: Path) -> None:
    """Anh minh hoa: 1 anh test o muc 2 cua moi bien dang."""
    ip = sorted((TEST_DIR / "images").glob("*.jpg"))[5]
    tiles = []
    for set_name in ["clean"] + [f"{n}_2" for n in CORRUPTIONS]:
        im = imread(OUT_ROOT / set_name / "images" / ip.name)
        im = cv2.resize(im, (320, 320))
        cv2.putText(im, set_name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(im, set_name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % 5:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
    imwrite(path, np.vstack(rows), 90)


FIELDS = ["model", "imgsz", "tta", "set", "corruption", "level", "precision", "recall", "map50", "map50_95",
          "map50_95_helmet", "map50_95_nohelmet"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="ten_weights:imgsz[:tta], vd e2_s42:800:tta")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    sets = build_sets()
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    examples_grid(DOCS_DIR / "results" / "robustness_examples.jpg")
    print(f"{len(sets)} bo anh trong {OUT_ROOT}")
    if args.build_only:
        return

    from ultralytics import YOLO
    from ..modeling.train import metrics_to_dict

    done = set()
    if CSV_PATH.exists():
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            done = {(r["model"], r["imgsz"], r["tta"], r["set"]) for r in csv.DictReader(f)}
    else:
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    for spec in args.models:
        parts = spec.split(":")
        wname, imgsz, tta = parts[0], int(parts[1]), len(parts) > 2 and parts[2] == "tta"
        model = YOLO(str(WEIGHTS_DIR / f"{wname}.pt"))
        for set_name, name, lvl, yml in sets:
            key = (wname, str(imgsz), str(int(tta)), set_name)
            if key in done:
                continue
            m = model.val(data=str(yml), split="test", imgsz=imgsz, augment=tta, device=args.device,
                          workers=args.workers, plots=False, verbose=False, batch=8,
                          project=str(PROJECT_ROOT / "outputs" / "robustness_val"), name="tmp", exist_ok=True)
            d = metrics_to_dict(m)
            pc = d["per_class"]
            row = {"model": wname, "imgsz": imgsz, "tta": int(tta), "set": set_name, "corruption": name, "level": lvl,
                   "precision": d["precision"], "recall": d["recall"], "map50": d["map50"], "map50_95": d["map50_95"],
                   "map50_95_helmet": pc.get("helmet", {}).get("map50_95"),
                   "map50_95_nohelmet": pc.get("no helmet", {}).get("map50_95")}
            with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
            print(f"{wname} {imgsz} tta={int(tta)} {set_name:14s} mAP50-95 {d['map50_95']:.4f}  mAP50 {d['map50']:.4f}", flush=True)


if __name__ == "__main__":
    main()
