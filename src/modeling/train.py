"""Train mot cau hinh thi nghiem va danh gia tren tap test.

Cau hinh nam trong configs/exp/<exp>.yaml. Script nay:
  1. Train YOLO voi tham so trong config.
  2. Danh gia tren split=test cua data yaml.
  3. Luu metrics + copy best.pt + ghi mot dong vao results/experiments.csv.

Chay:
    python -m src.modeling.train --exp e0 --data configs/data_v2_resolved.yaml
    python -m src.modeling.train --exp e1 --seed 0 --device 0
    python -m src.modeling.train --exp e1 --override epochs=150 imgsz=800

Tren Colab nen dat bien moi truong PROJECT_DIR tro ve thu muc project tren Drive
de runs/ va weights/ duoc luu ben vung.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from ..core.common import (
    CLASS_NAMES,
    EXPERIMENTS_CSV,
    EXP_CONFIG_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    RESULTS_DIR,
    WEIGHTS_DIR,
    append_experiment,
    ensure_dirs,
    load_yaml,
    save_json,
    set_seed,
)

# Cac khoa chi dung cho script, khong truyen vao Ultralytics
META_KEYS = {"name", "notes", "description", "model"}


def metrics_to_dict(metrics) -> dict:
    """Chuyen doi tuong metrics cua Ultralytics thanh dict de luu."""
    rd = dict(getattr(metrics, "results_dict", {}) or {})
    out = {
        "precision": rd.get("metrics/precision(B)"),
        "recall": rd.get("metrics/recall(B)"),
        "map50": rd.get("metrics/mAP50(B)"),
        "map50_95": rd.get("metrics/mAP50-95(B)"),
        "per_class": {},
    }
    box = getattr(metrics, "box", None)
    names = getattr(metrics, "names", None) or CLASS_NAMES
    if not isinstance(names, dict):
        names = {i: n for i, n in enumerate(names)}
    if box is not None:
        for i, name in names.items():
            try:
                out["per_class"][name] = {
                    "precision": float(box.p[i]),
                    "recall": float(box.r[i]),
                    "map50": float(box.ap50[i]),
                    "map50_95": float(box.ap[i]),
                }
            except Exception:
                continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="ten file config trong configs/exp")
    ap.add_argument("--data", default="configs/data_v2a_resolved.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--override", nargs="*", default=[], help="ghi de tham so, vi du: epochs=150 imgsz=800")
    args = ap.parse_args()

    ensure_dirs()
    cfg_path = EXP_CONFIG_DIR / f"{args.exp}.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"Khong thay config: {cfg_path}")
    cfg = load_yaml(cfg_path)

    for item in args.override:
        key, _, value = item.partition("=")
        if not key:
            continue
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() in {"true", "false"}:
                    value = value.lower() == "true"
        cfg[key] = value

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    if not data_path.exists():
        raise SystemExit(f"Khong thay data yaml: {data_path}\nChay: python -m src.data.prepare_data --out {args.data}")

    model_name = cfg.get("model", "yolov8s.pt")
    local = PROJECT_ROOT / "weights" / "pretrained" / model_name
    if local.exists():  # dung ban pretrained da tai san (khong co thi Ultralytics tu tai ve)
        model_name = str(local)
    run_name = f"{args.exp}_s{seed}"
    train_kwargs = {k: v for k, v in cfg.items() if k not in META_KEYS and k != "seed"}
    train_kwargs.update({
        "data": str(data_path),
        "project": str(RUNS_DIR),
        "name": run_name,
        "exist_ok": True,
        "seed": seed,
        "device": args.device,
        "resume": bool(args.resume),
    })

    from ultralytics import YOLO

    print(f"[train] exp={args.exp} model={model_name} seed={seed}")
    print(f"[train] data={data_path}")
    print(f"[train] kwargs={ {k: v for k, v in train_kwargs.items() if k not in ('project',)} }")

    t0 = time.time()
    model = YOLO(model_name)
    model.train(**train_kwargs)
    train_minutes = (time.time() - t0) / 60

    best = RUNS_DIR / run_name / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"Khong thay best.pt tai {best}")

    imgsz = int(train_kwargs.get("imgsz", 640))
    print(f"[train] danh gia tren test voi imgsz={imgsz}")
    best_model = YOLO(str(best))
    metrics = best_model.val(data=str(data_path), split="test", imgsz=imgsz, device=args.device, verbose=False,
                              workers=int(train_kwargs.get("workers", 8)), plots=bool(train_kwargs.get("plots", True)))
    m = metrics_to_dict(metrics)

    weights_out = WEIGHTS_DIR / f"{run_name}.pt"
    shutil.copy2(best, weights_out)

    result = {
        "exp": args.exp,
        "run_name": run_name,
        "seed": seed,
        "model": model_name,
        "imgsz": imgsz,
        "epochs": train_kwargs.get("epochs"),
        "batch": train_kwargs.get("batch"),
        "data": str(data_path),
        "weights": str(weights_out),
        "train_minutes": round(train_minutes, 2),
        "config": cfg,
        "test_metrics": m,
    }
    save_json(result, RESULTS_DIR / f"{run_name}.json")

    pc = m.get("per_class", {})
    append_experiment({
        "exp": args.exp,
        "seed": seed,
        "model": model_name,
        "imgsz": imgsz,
        "epochs": train_kwargs.get("epochs"),
        "batch": train_kwargs.get("batch"),
        "data": data_path.name,
        "weights": str(weights_out.relative_to(PROJECT_ROOT)),
        "precision": m.get("precision"),
        "recall": m.get("recall"),
        "map50": m.get("map50"),
        "map50_95": m.get("map50_95"),
        "p_helmet": pc.get("helmet", {}).get("precision"),
        "r_helmet": pc.get("helmet", {}).get("recall"),
        "map50_helmet": pc.get("helmet", {}).get("map50"),
        "map50_95_helmet": pc.get("helmet", {}).get("map50_95"),
        "p_nohelmet": pc.get("no helmet", {}).get("precision"),
        "r_nohelmet": pc.get("no helmet", {}).get("recall"),
        "map50_nohelmet": pc.get("no helmet", {}).get("map50"),
        "map50_95_nohelmet": pc.get("no helmet", {}).get("map50_95"),
        "train_minutes": round(train_minutes, 2),
        "notes": cfg.get("notes", ""),
    })

    print("[train] ===== KET QUA TEST =====")
    print(f"[train] P={m.get('precision'):.4f} R={m.get('recall'):.4f} mAP50={m.get('map50'):.4f} mAP50-95={m.get('map50_95'):.4f}")
    for name, v in pc.items():
        print(f"[train] {name}: P={v['precision']:.4f} R={v['recall']:.4f} mAP50={v['map50']:.4f} mAP50-95={v['map50_95']:.4f}")
    print(f"[train] weights: {weights_out}")
    print(f"[train] log    : {EXPERIMENTS_CSV}")


if __name__ == "__main__":
    main()
