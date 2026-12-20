"""Phan tich phat hien o muc detection: khop du doan voi nhan, quet confidence,
thong ke theo kich thuoc, gan nhan nguyen nhan loi va xuat anh minh hoa.

Script nay bo sung cho mAP cua Ultralytics:
  - mAP cho biet chat luong tong the, con script nay cho biet CU THE sai o dau.
  - Tinh P/R/F1 tai nguong conf cu the, theo lop va theo kich thuoc vat the.
  - Gan tag nguyen nhan cho tung FP/FN (vat the nho, mep anh, nham lop,
    nghi thieu nhan...) de viet phan phan tich loi trong bao cao.

Chay:
    python -m src.modeling.analyze --weights weights/e0_s42.pt --tag e0
    python -m src.modeling.analyze --weights weights/e3_s42.pt --tag e3 --imgsz 800 --conf 0.25

Ket qua trong docs/eval/<tag>/:
    summary.json, details.csv, per_class.csv, per_size.csv,
    conf_sweep.csv, conf_sweep.png, report.md, images/*.jpg
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.common import CLASS_NAMES, DOCS_DIR, PROCESSED_DATA_DIR, data_root, ensure_dirs, read_label_file, split_pairs

DEFAULT_DATA = PROCESSED_DATA_DIR / "helmet_dataset_v2a"
from ..core.geom import iou_xyxy, size_bucket, touches_border, xywhn_to_xyxy

GT_COLORS = {0: (0, 190, 0), 1: (0, 120, 255)}
FP_COLOR = (235, 60, 30)
FN_COLOR = (255, 170, 0)
TP_COLOR = (200, 200, 200)


def _font(size: int = 14):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def predict_image(model, path: Path, imgsz: int, device: str) -> dict:
    r = model.predict(source=str(path), conf=0.01, iou=0.7, imgsz=imgsz, device=device, verbose=False, max_det=300)[0]
    with Image.open(path) as im:
        W, H = im.size
    preds = []
    boxes = getattr(r, "boxes", None)
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
            preds.append({
                "cls": int(c),
                "conf": float(p),
                "box": (x1 / W, y1 / H, x2 / W, y2 / H),
            })
    return {"image": path.name, "path": path, "width": W, "height": H, "preds": preds}


def load_gt(lbl_path: Path) -> list[dict]:
    out = []
    for cls, x, y, w, h in read_label_file(lbl_path):
        out.append({"cls": cls, "box": xywhn_to_xyxy(x, y, w, h), "xywhn": (x, y, w, h), "area": w * h})
    return out


def match(preds: list[dict], gts: list[dict], conf_thr: float, iou_thr: float = 0.5) -> list[dict]:
    """Ghep cap tham lam theo confidence. Tra ve danh sach TP/FP/FN."""
    preds = sorted([p for p in preds if p["conf"] >= conf_thr], key=lambda p: -p["conf"])
    used = [False] * len(gts)
    rows: list[dict] = []

    for p in preds:
        best_j, best_iou = -1, 0.0
        best_any_j, best_any_iou = -1, 0.0
        for j, g in enumerate(gts):
            ov = iou_xyxy(p["box"], g["box"])
            if ov > best_any_iou:
                best_any_iou, best_any_j = ov, j
            if used[j] or g["cls"] != p["cls"]:
                continue
            if ov > best_iou:
                best_iou, best_j = ov, j
        if best_j >= 0 and best_iou >= iou_thr:
            used[best_j] = True
            g = gts[best_j]
            rows.append({
                "type": "TP",
                "cls": p["cls"],
                "conf": p["conf"],
                "iou": round(best_iou, 4),
                "area": g["area"],
                "bucket": size_bucket(g["area"]),
                "box": p["box"],
                "gt_box": g["box"],
                "max_iou_any": round(best_any_iou, 4),
            })
        else:
            area = (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
            other_cls_iou = 0.0
            if best_any_j >= 0 and gts[best_any_j]["cls"] != p["cls"]:
                other_cls_iou = best_any_iou
            rows.append({
                "type": "FP",
                "cls": p["cls"],
                "conf": p["conf"],
                "iou": 0.0,
                "area": area,
                "bucket": size_bucket(area),
                "box": p["box"],
                "gt_box": None,
                "max_iou_any": round(best_any_iou, 4),
                "other_class_iou": round(other_cls_iou, 4),
            })

    for j, g in enumerate(gts):
        if not used[j]:
            rows.append({
                "type": "FN",
                "cls": g["cls"],
                "conf": 0.0,
                "iou": 0.0,
                "area": g["area"],
                "bucket": size_bucket(g["area"]),
                "box": g["box"],
                "gt_box": g["box"],
                "max_iou_any": 0.0,
            })
    return rows


def prf(rows: list[dict]) -> dict:
    tp = sum(1 for r in rows if r["type"] == "TP")
    fp = sum(1 for r in rows if r["type"] == "FP")
    fn = sum(1 for r in rows if r["type"] == "FN")
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def tag_errors(rows: list[dict], n_gt: int) -> None:
    """Gan tag nguyen nhan truc tiep vao tung dong FP/FN."""
    for r in rows:
        if r["type"] == "FP":
            tags = []
            if r["conf"] < 0.35:
                tags.append("low_conf")
            if r["area"] < 0.01:
                tags.append("tiny")
            if touches_border(*_box_to_xywhn(r["box"])):
                tags.append("edge")
            if r.get("other_class_iou", 0) >= 0.5:
                tags.append("class_confusion")
            elif 0.3 <= r["max_iou_any"] < 0.5:
                tags.append("near_miss")
            if r["conf"] >= 0.5 and r["max_iou_any"] < 0.1:
                tags.append("possible_missing_label")
            r["tags"] = "|".join(tags)
        elif r["type"] == "FN":
            tags = []
            if r["area"] < 0.01:
                tags.append("tiny")
            if touches_border(*_box_to_xywhn(r["box"])):
                tags.append("edge")
            if n_gt >= 5:
                tags.append("crowded")
            r["tags"] = "|".join(tags)
        else:
            r["tags"] = ""


def _box_to_xywhn(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def draw_errors(path: Path, rows: list[dict], out_path: Path) -> None:
    with Image.open(path) as im:
        im = im.convert("RGB")
    W, H = im.size
    draw = ImageDraw.Draw(im)
    font = _font(max(12, int(min(W, H) / 45)))

    def rect(box, color, label, width=3):
        x1, y1, x2, y2 = box
        draw.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=color, width=width)
        if label:
            ty = max(0, y1 * H - font.size - 3)
            bbox = draw.textbbox((x1 * W + 2, ty), label, font=font)
            draw.rectangle(bbox, fill=color)
            draw.text((x1 * W + 2, ty), label, fill=(255, 255, 255), font=font)

    for r in rows:
        name = CLASS_NAMES.get(r["cls"], str(r["cls"]))
        if r["type"] == "TP":
            rect(r["box"], TP_COLOR, "", width=2)
        elif r["type"] == "FP":
            rect(r["box"], FP_COLOR, f"FP {name} {r['conf']:.2f}", width=4)
        else:
            rect(r["gt_box"], FN_COLOR, f"FN {name}", width=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True, help="ten ngan gon cua cau hinh, vi du e0")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="thu muc dataset (mac dinh helmet_dataset_v2a de cung tap test voi luc train)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-images", type=int, default=40)
    args = ap.parse_args()

    ensure_dirs()
    root = Path(args.data).expanduser().resolve() if args.data else data_root()
    out_dir = DOCS_DIR / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(args.weights)
    pairs = split_pairs(args.split, root)
    print(f"[analyze] {len(pairs)} anh {args.split}, weights={args.weights}")

    per_image: dict[str, dict] = {}
    for img_path, lbl_path in pairs:
        data = predict_image(model, img_path, args.imgsz, args.device)
        data["gts"] = load_gt(lbl_path)
        per_image[img_path.name] = data

    # 1) Matching tai nguong conf chon truoc
    all_rows: list[dict] = []
    details: list[dict] = []
    for name, data in per_image.items():
        rows = match(data["preds"], data["gts"], args.conf, args.iou)
        tag_errors(rows, len(data["gts"]))
        for r in rows:
            r["image"] = name
            all_rows.append(r)
            details.append({
                "image": name,
                "type": r["type"],
                "class": CLASS_NAMES.get(r["cls"], r["cls"]),
                "confidence": round(r["conf"], 4),
                "iou": r["iou"],
                "area": round(r["area"], 5),
                "bucket": r["bucket"],
                "tags": r["tags"],
                "cx": round(_box_to_xywhn(r["box"])[0], 4),
                "cy": round(_box_to_xywhn(r["box"])[1], 4),
                "w": round(_box_to_xywhn(r["box"])[2], 4),
                "h": round(_box_to_xywhn(r["box"])[3], 4),
            })

    overall = prf(all_rows)
    per_class = {}
    for cls, cname in CLASS_NAMES.items():
        per_class[cname] = prf([r for r in all_rows if r["cls"] == cls])
    per_size = {}
    for bucket in ("small", "medium", "large"):
        per_size[bucket] = prf([r for r in all_rows if r["bucket"] == bucket])

    # 2) Khoang tin cay 95% cho P/R/F1 bang bootstrap theo anh (test nho -> can bao CI)
    by_image_rows: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_image_rows[r["image"]].append(r)
    rng = np.random.default_rng(0)
    names = list(per_image)
    boot = []
    for _ in range(1000):
        pick = rng.integers(0, len(names), len(names))
        rows = []
        for idx in pick:
            rows.extend(by_image_rows[names[int(idx)]])
        m = prf(rows)
        boot.append([m["precision"], m["recall"], m["f1"]])
    boot = np.array(boot)
    ci95 = {
        "precision": [float(np.percentile(boot[:, 0], 2.5)), float(np.percentile(boot[:, 0], 97.5))],
        "recall": [float(np.percentile(boot[:, 1], 2.5)), float(np.percentile(boot[:, 1], 97.5))],
        "f1": [float(np.percentile(boot[:, 2], 2.5)), float(np.percentile(boot[:, 2], 97.5))],
    }

    # 2) Quet confidence
    sweep = []
    for conf in np.round(np.arange(0.05, 0.71, 0.05), 2):
        rows = []
        for data in per_image.values():
            rows.extend(match(data["preds"], data["gts"], float(conf), args.iou))
        m = prf(rows)
        m["conf"] = float(conf)
        sweep.append(m)
    with open(out_dir / "conf_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["conf", "tp", "fp", "fn", "precision", "recall", "f1"])
        w.writeheader()
        w.writerows(sweep)

    plt.figure(figsize=(6.4, 3.8))
    plt.plot([s["conf"] for s in sweep], [s["precision"] for s in sweep], marker="o", label="precision")
    plt.plot([s["conf"] for s in sweep], [s["recall"] for s in sweep], marker="s", label="recall")
    plt.plot([s["conf"] for s in sweep], [s["f1"] for s in sweep], marker="^", label="F1")
    plt.axvline(args.conf, color="gray", ls="--", lw=1)
    plt.xlabel("confidence threshold")
    plt.ylabel("score")
    plt.title(f"Confidence sweep - {args.tag}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "conf_sweep.png")
    plt.close()

    best_f1 = max(sweep, key=lambda s: s["f1"])
    precision_90 = next((s for s in sweep if s["precision"] >= 0.90), None)

    # 3) Chi tiet + thong ke tag
    with open(out_dir / "details.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "type", "class", "confidence", "iou", "area", "bucket", "tags", "cx", "cy", "w", "h"])
        w.writeheader()
        w.writerows(details)

    tag_counts = Counter()
    for r in all_rows:
        if r["type"] in {"FP", "FN"}:
            for t in (r["tags"] or "none").split("|"):
                tag_counts[f"{r['type']}:{t}"] += 1

    errors_by_image = defaultdict(lambda: {"fp": 0, "fn": 0})
    for r in all_rows:
        if r["type"] == "FP":
            errors_by_image[r["image"]]["fp"] += 1
        elif r["type"] == "FN":
            errors_by_image[r["image"]]["fn"] += 1
    worst = sorted(errors_by_image.items(), key=lambda kv: -(kv[1]["fp"] + kv[1]["fn"]))[: args.max_images]

    for name, _ in worst:
        data = per_image[name]
        rows = match(data["preds"], data["gts"], args.conf, args.iou)
        tag_errors(rows, len(data["gts"]))
        draw_errors(data["path"], rows, out_dir / "images" / name)

    summary = {
        "tag": args.tag,
        "weights": str(args.weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "images": len(per_image),
        "gt_boxes": sum(len(d["gts"]) for d in per_image.values()),
        "overall": overall,
        "ci95_bootstrap": ci95,
        "per_class": per_class,
        "per_size": per_size,
        "error_tags": dict(tag_counts.most_common()),
        "conf_sweep_best_f1": best_f1,
        "conf_sweep_precision_90": precision_90,
        "images_with_errors": len(errors_by_image),
        "top_error_images": [{"image": k, **v} for k, v in worst],
    }
    import json

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(out_dir / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "tp", "fp", "fn", "precision", "recall", "f1"])
        w.writeheader()
        for k, v in per_class.items():
            w.writerow({"class": k, **v})
    with open(out_dir / "per_size.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["bucket", "tp", "fp", "fn", "precision", "recall", "f1"])
        w.writeheader()
        for k, v in per_size.items():
            w.writerow({"bucket": k, **v})

    lines = [
        f"# Phan tich loi - {args.tag}",
        "",
        f"- Weights: `{args.weights}`",
        f"- Split: {args.split} ({len(per_image)} anh, {summary['gt_boxes']} box GT)",
        f"- Nguong: conf {args.conf}, IoU {args.iou}, imgsz {args.imgsz}",
        "",
        "## 1. Tong quan",
        "",
        f"- TP {overall['tp']} / FP {overall['fp']} / FN {overall['fn']}",
        f"- Precision **{overall['precision']:.3f}** - Recall **{overall['recall']:.3f}** - F1 **{overall['f1']:.3f}**",
        f"- Khoang tin cay 95% (bootstrap 1000 lan theo anh): P [{ci95['precision'][0]:.3f}, {ci95['precision'][1]:.3f}], R [{ci95['recall'][0]:.3f}, {ci95['recall'][1]:.3f}], F1 [{ci95['f1'][0]:.3f}, {ci95['f1'][1]:.3f}]",
        f"- So anh co it nhat 1 loi: {len(errors_by_image)}/{len(per_image)}",
        "",
        "## 2. Theo lop",
        "",
        "| lop | TP | FP | FN | P | R | F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in per_class.items():
        lines.append(f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |")
    lines += ["", "## 3. Theo kich thuoc", "", "| nhom | TP | FP | FN | P | R | F1 |", "|---|---|---|---|---|---|---|"]
    for k, v in per_size.items():
        lines.append(f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |")
    lines += [
        "",
        "## 4. Nguyen nhan loi (tag tu dong)",
        "",
        "Tag duoc gan theo quy tac, dung de dinh huong phan tich chu khong phai ket luan cuoi cung.",
        "",
    ]
    for k, v in tag_counts.most_common():
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        "Y nghia:",
        "",
        "- `FP:possible_missing_label` + conf cao + khong gan GT nao -> rat co the nhan thieu (kiem tra lai anh).",
        "- `FP:class_confusion` -> model nham helmet <-> no helmet.",
        "- `FP:near_miss` -> dinh vi chua chuan (IoU 0.3-0.5).",
        "- `FP:edge` / `FN:edge` -> vat the bi cat o mep anh.",
        "- `FP:tiny` / `FN:tiny` -> vat the nho, can imgsz lon hon.",
        "- `FN:crowded` -> canh dong nguoi, de bo sot.",
        "",
        "## 5. Chon nguong confidence",
        "",
        f"- Nguong cho F1 tot nhat: **{best_f1['conf']:.2f}** (P {best_f1['precision']:.3f} / R {best_f1['recall']:.3f} / F1 {best_f1['f1']:.3f})",
    ]
    if precision_90:
        lines.append(f"- Nguong de Precision >= 0.90: **{precision_90['conf']:.2f}** (R {precision_90['recall']:.3f})")
    else:
        lines.append("- Khong dat Precision >= 0.90 trong dai conf 0.05-0.70.")
    lines += [
        "",
        "## 6. Anh loi nhieu nhat",
        "",
        "| anh | FP | FN |",
        "|---|---|---|",
    ]
    for name, v in worst[:20]:
        lines.append(f"| {name} | {v['fp']} | {v['fn']} |")
    lines += [
        "",
        f"Anh minh hoa (GT xanh la helmet / xanh duong no helmet, FP do, FN cam): `images/`",
        "",
        "![conf sweep](conf_sweep.png)",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[analyze] P={overall['precision']:.4f} R={overall['recall']:.4f} F1={overall['f1']:.4f}")
    print(f"[analyze] FP={overall['fp']} FN={overall['fn']} | anh loi: {len(errors_by_image)}/{len(per_image)}")
    print(f"[analyze] bao cao: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
