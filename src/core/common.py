"""Cac ham dung chung: duong dan, doc/ghi nhan, seed, ghi log thi nghiem.

Moi script trong project deu import tu day de dam bao cung mot quy uoc
ve duong dan va dinh dang ket qua.
"""
from __future__ import annotations

import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# Duong dan goc
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
EXP_CONFIG_DIR = CONFIG_DIR / "exp"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DOCS_DIR = PROJECT_ROOT / "docs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"              # dataset goc (v1)
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # dataset da lam sach (v2a, v2b)
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"

SPLITS = ("train", "valid", "test")
CLASS_NAMES = {0: "helmet", 1: "no helmet"}

# Thu tu cot co dinh trong experiments.csv
EXPERIMENT_COLUMNS = [
    "timestamp",
    "exp",
    "seed",
    "model",
    "imgsz",
    "epochs",
    "batch",
    "data",
    "weights",
    "precision",
    "recall",
    "map50",
    "map50_95",
    "p_helmet",
    "r_helmet",
    "map50_helmet",
    "map50_95_helmet",
    "p_nohelmet",
    "r_nohelmet",
    "map50_nohelmet",
    "map50_95_nohelmet",
    "train_minutes",
    "notes",
]


def data_root() -> Path:
    """Thu muc dataset goc (co train/ valid/ test/).

    Uu tien bien moi truong HELMET_DATA_ROOT de chay duoc ca tren Colab
    lan tren may ca nhan ma khong phai sua code.
    """
    env = os.environ.get("HELMET_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (RAW_DATA_DIR / "helmet_dataset_clean").resolve()


def ensure_dirs() -> None:
    for d in (RUNS_DIR, RESULTS_DIR, WEIGHTS_DIR, DOCS_DIR, EXP_CONFIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# IO co ban
# --------------------------------------------------------------------------
def load_yaml(path: str | Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(obj: dict, path: str | Path) -> None:
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------
# Nhan YOLO (dinh dang: class x_center y_center width height, chuan hoa 0-1)
# --------------------------------------------------------------------------
def read_label_file(path: str | Path) -> list[tuple[int, float, float, float, float]]:
    """Doc file nhan, tra ve list (cls, x, y, w, h). Bo qua dong loi."""
    rows: list[tuple[int, float, float, float, float]] = []
    path = Path(path)
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        rows.append((cls, x, y, w, h))
    return rows


def write_label_file(path: str | Path, rows: list[tuple]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(
        f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows
    )
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def image_files(split: str, root: Path | None = None) -> list[Path]:
    root = root or data_root()
    folder = root / split / "images"
    if not folder.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def label_path_for(image_path: Path, root: Path | None = None) -> Path:
    root = root or data_root()
    return root / image_path.parent.name.replace("images", "labels") / (image_path.stem + ".txt")


def split_pairs(split: str, root: Path | None = None) -> list[tuple[Path, Path]]:
    root = root or data_root()
    return [(img, root / split / "labels" / (img.stem + ".txt")) for img in image_files(split, root)]


# --------------------------------------------------------------------------
# Log thi nghiem
# --------------------------------------------------------------------------
def append_experiment(row: dict) -> None:
    """Them mot dong vao results/experiments.csv (tao header neu chua co)."""
    ensure_dirs()
    row = {k: row.get(k, "") for k in EXPERIMENT_COLUMNS}
    row["timestamp"] = row["timestamp"] or datetime.now().isoformat(timespec="seconds")
    exists = EXPERIMENTS_CSV.exists()
    with open(EXPERIMENTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def fmt(x, digits: int = 4) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
