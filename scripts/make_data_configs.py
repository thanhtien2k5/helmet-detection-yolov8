"""Tao cac file configs/data_*_resolved.yaml tro dung vao thu muc data/ tren may nay.

Chay sau khi da co data/raw/helmet_dataset_clean (xem data/README.md) va da build v2a/v2b:
    python scripts/make_data_configs.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
names = "nc: 2\nnames:\n  0: helmet\n  1: no helmet\n"


def simple(path):
    return f"path: {path}\ntrain: train/images\nval: valid/images\ntest: test/images\n" + names


cfgs = {
    "data_v1_resolved.yaml": simple(D / "raw" / "helmet_dataset_clean"),
    "data_v2a_resolved.yaml": simple(D / "processed" / "helmet_dataset_v2a"),
    "data_v2b_resolved.yaml": simple(D / "processed" / "helmet_dataset_v2b"),
    # v2c: train cua v2a + valid sach cua v2b + test cua v2a
    "data_v2c_resolved.yaml": (
        f"train: {D / 'processed' / 'helmet_dataset_v2a' / 'train' / 'images'}\n"
        f"val: {D / 'processed' / 'helmet_dataset_v2b' / 'valid' / 'images'}\n"
        f"test: {D / 'processed' / 'helmet_dataset_v2a' / 'test' / 'images'}\n" + names
    ),
}
out = ROOT / "configs"
out.mkdir(exist_ok=True)
for k, v in cfgs.items():
    (out / k).write_text(v, encoding="utf-8")
    print("da ghi", out / k)
