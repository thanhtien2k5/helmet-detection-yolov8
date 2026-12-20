"""Sinh hinh cho bao cao vao docs/report/figures/ tu ket qua da luu (khong train lai).

Hinh 1-4 chi doc CSV; hinh 5 (truong hop dung/sai) chay du doan E0 va mo hinh cuoi tren tap test (can GPU hoac CPU, ~1 phut).

Chay:
    python scripts/make_report_figures.py            # tat ca
    python scripts/make_report_figures.py --no-cases # bo hinh 5
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "report" / "figures"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, RED, GREEN = "#3a6ea5", "#9aa3ad", "#c0504d", "#4f9a5a"


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_ladder():
    rows = read_csv(ROOT / "results" / "experiments.csv")
    by = defaultdict(dict)
    for r in rows:
        by[r["exp"]][r["seed"]] = float(r["map50_95"])
    order = [("e0", "E0\nbaseline\n(v2a, 640)"), ("e7_data_v2b", "E7\nbỏ chân dung\n(v2b)"), ("e8_data_v2c", "E8\nvalid sạch\n(v2c)"),
             ("e2", "E2\nimgsz 800"), ("e3", "E3\naug mạnh"), ("e10_freeze", "E10\nfreeze 10"),
             ("e11_yolo11s", "E11\nYOLO11s"), ("e3b_150ep", "E3b\naug + 150ep"),
             ("e12_geo", "E12\nE2 + hình học"), ("e13_nogeo", "E13\nE3 bỏ hình học")]
    kept = {"e0", "e8_data_v2c", "e2"}
    fig, ax = plt.subplots(figsize=(10.5, 4))
    for i, (e, lab) in enumerate(order):
        v = list(by[e].values())
        m = st.mean(v)
        sd = st.stdev(v) if len(v) > 1 else 0
        ax.bar(i, m, color=BLUE if e in kept else GREY, yerr=sd if sd else None, capsize=4)
        ax.text(i, m + (sd or 0) + 0.004, f"{m:.3f}" + (f"\n±{sd:.3f}" if sd else ""), ha="center", va="bottom", fontsize=8)
    e0 = st.mean(by["e0"].values())
    ax.axhline(e0, color=RED, ls="--", lw=1)
    ax.text(9.45, e0 + 0.002, "đường đỏ: E0 (TB 3 seed)", color=RED, ha="right", va="bottom", fontsize=8)
    ax.set_xticks(range(len(order)), [l for _, l in order], fontsize=8)
    ax.set_ylim(0.45, 0.64)
    ax.set_ylabel("mAP50-95 (test, 75 ảnh)")
    ax.set_title("Chuỗi thí nghiệm: xanh = giữ lại, xám = bác bỏ; thanh lỗi = độ lệch chuẩn 3 seed")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ladder.png", dpi=160)
    plt.close(fig)


def fig_curves():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for tag, lab, col in [("e0_s42", "E0 (640)", GREY), ("e2_s42", "E2 (800)", BLUE)]:
        rows = read_csv(ROOT / "runs" / tag / "results.csv")
        ep = [int(float(r["epoch"])) for r in rows]
        g = lambda k: [float(r[k]) for r in rows]
        axes[0].plot(ep, g("train/box_loss"), color=col, ls="-", label=f"{lab} train")
        axes[0].plot(ep, g("val/box_loss"), color=col, ls="--", label=f"{lab} val")
        axes[1].plot(ep, g("train/cls_loss"), color=col, ls="-", label=f"{lab} train")
        axes[1].plot(ep, g("val/cls_loss"), color=col, ls="--", label=f"{lab} val")
        axes[2].plot(ep, g("metrics/mAP50-95(B)"), color=col, label=lab)
    axes[0].set_title("Box loss")
    axes[0].set_ylim(0.3, 2.0)
    axes[1].set_title("Classification loss")
    axes[1].set_ylim(0, 3)
    axes[2].set_title("mAP50-95 trên valid theo epoch\n(E0: valid v2a có chân dung; E2: valid v2c sạch)", fontsize=9)
    for a in axes:
        a.set_xlabel("epoch")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_curves.png", dpi=160)
    plt.close(fig)


def fig_inference():
    rows = read_csv(ROOT / "docs" / "results" / "final_inference.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    labels = []
    for j, split in enumerate(["val", "test"]):
        sel = [r for r in rows if r["split"] == split]
        xs = np.arange(len(sel)) + (j - 0.5) * 0.38
        ax.bar(xs, [float(r["mean"]) for r in sel], 0.38, yerr=[float(r["std"]) for r in sel], capsize=3,
               color=[BLUE, GREY][j], label="valid v2c (dùng để chọn)" if split == "val" else "test (chỉ báo cáo)")
        labels = [f"{r['imgsz']}\n{'TTA' if r['tta'] == '1' else 'không TTA'}" for r in sel]
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylim(0.5, 0.7)
    ax.set_ylabel("mAP50-95 (TB 3 seed)")
    ax.set_title("Quét cấu hình suy luận cho E2 — chọn 800 + TTA theo valid")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_inference.png", dpi=160)
    plt.close(fig)


def fig_robustness():
    rows = read_csv(ROOT / "docs" / "results" / "robustness.csv")
    g = defaultdict(list)
    for r in rows:
        grp = "E2 800+TTA" if r["model"].startswith("e2") and r["tta"] == "1" else ("E2 800" if r["model"] == "e2_s42" else "E0 640")
        g[(grp, r["corruption"], int(r["level"]))].append(float(r["map50_95"]))
    names = {"gauss_blur": "Mờ Gauss", "motion_blur": "Mờ chuyển động", "dark": "Thiếu sáng", "overexposed": "Chói sáng",
             "noise": "Nhiễu", "jpeg": "Nén JPEG", "fog": "Sương mù", "low_res": "Độ phân giải thấp", "far": "Người ở xa"}
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.5), sharex=True, sharey=True)
    for ax, (k, title) in zip(axes.ravel(), names.items()):
        for grp, col, ls in [("E2 800+TTA", BLUE, "-"), ("E2 800", BLUE, ":"), ("E0 640", GREY, "-")]:
            ys = [st.mean(g[(grp, "clean", 0)])] + [st.mean(g[(grp, k, l)]) for l in (1, 2, 3)]
            ax.plot([0, 1, 2, 3], ys, color=col, ls=ls, marker="o", ms=3, label=grp)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([0, 1, 2, 3], ["sạch", "1", "2", "3"])
    axes[0, 0].legend(fontsize=7)
    for a in axes[:, 0]:
        a.set_ylabel("mAP50-95")
    for a in axes[-1]:
        a.set_xlabel("mức biến dạng")
    fig.suptitle("Độ bền khi ảnh xấu (test 75 ảnh; E2 800+TTA = TB 3 seed)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_robustness.png", dpi=160)
    plt.close(fig)


def fig_cases(device: str):
    """Truong hop dung/sai: so E0 (640) va mo hinh cuoi (E2 800 + TTA) tren tung anh test, IoU 0.5, conf 0.25."""
    import cv2
    from ultralytics import YOLO
    from src.validation.bootstrap_ci import iou_matrix, load_gt

    gts = load_gt()
    models = {"E0": (YOLO(str(ROOT / "weights" / "e0_s42.pt")), 640, False),
              "E2": (YOLO(str(ROOT / "weights" / "e2_s42.pt")), 800, True)}
    res = {}
    for k, (m, sz, tta) in models.items():
        res[k] = []
        for ip, gcls, gxy in gts:
            img = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR)
            r = m.predict(img, imgsz=sz, augment=tta, conf=0.25, iou=0.5, device=device, verbose=False)[0]
            pxy, pc = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            iou = iou_matrix(gxy, pxy) * (gcls[:, None] == pc[None, :]) if len(gxy) and len(pxy) else np.zeros((len(gxy), len(pxy)))
            tp, used = 0, set()
            for gi in range(len(gxy)):
                cand = [(iou[gi, j], j) for j in range(len(pxy)) if j not in used and iou[gi, j] >= 0.5]
                if cand:
                    used.add(max(cand)[1])
                    tp += 1
            res[k].append({"img": img, "gxy": gxy, "gcls": gcls, "pxy": pxy, "pc": pc, "conf": r.boxes.conf.cpu().numpy(),
                           "tp": tp, "fp": len(pxy) - tp, "fn": len(gxy) - tp})
    err = lambda d: d["fp"] + d["fn"]
    idx = range(len(gts))
    fixed = sorted([i for i in idx if err(res["E2"][i]) == 0 and err(res["E0"][i]) > 0], key=lambda i: -err(res["E0"][i]))[:3]
    worse = sorted([i for i in idx if err(res["E2"][i]) > err(res["E0"][i])], key=lambda i: -(err(res["E2"][i]) - err(res["E0"][i])))[:2]
    both_bad = sorted([i for i in idx if err(res["E2"][i]) > 0 and err(res["E0"][i]) > 0 and i not in worse],
                      key=lambda i: -err(res["E2"][i]))[:3]

    def render(d, title):
        im = d["img"].copy()
        t = max(2, round(min(im.shape[:2]) / 250))
        for (x1, y1, x2, y2), c in zip(d["gxy"].astype(int), d["gcls"]):  # nhan that: vien trang
            cv2.rectangle(im, (x1, y1), (x2, y2), (255, 255, 255), t + 2)
        for (x1, y1, x2, y2), c in zip(d["pxy"].astype(int), d["pc"]):
            cv2.rectangle(im, (x1, y1), (x2, y2), (60, 180, 75) if c == 0 else (40, 40, 220), t)
        h = 300
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        return im[:, :, ::-1], f"{title}  TP {d['tp']} / FP {d['fp']} / FN {d['fn']}"

    groups = [("E2 sửa được lỗi của E0", fixed), ("Cả hai đều sai", both_bad), ("E2 sai nhiều hơn E0", worse)]
    nrow = sum(len(v) for _, v in groups)
    fig, axes = plt.subplots(nrow, 2, figsize=(9, 2.9 * nrow))
    r_ = 0
    for gname, ids in groups:
        for i in ids:
            for c_, k in enumerate(["E0", "E2"]):
                im, title = render(res[k][i], "E0 (640)" if k == "E0" else "E2 (800+TTA)")
                ax = axes[r_, c_]
                ax.imshow(im)
                ax.set_title(title, fontsize=8)
                ax.axis("off")
            axes[r_, 0].text(-0.02, 0.5, gname, transform=axes[r_, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8)
            r_ += 1
    fig.suptitle("Trắng: nhãn thật · xanh lá: dự đoán helmet · đỏ: dự đoán no helmet (conf 0.25, IoU 0.5)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "fig_cases.jpg", dpi=130)
    plt.close(fig)
    tot = {k: {m: sum(d[m] for d in res[k]) for m in ("tp", "fp", "fn")} for k in res}
    print("tong:", tot, "| sua duoc:", len([i for i in idx if err(res['E2'][i]) < err(res['E0'][i])]),
          "anh, kem hon:", len([i for i in idx if err(res['E2'][i]) > err(res['E0'][i])]), "anh")


def fig_confusion(device: str):
    """Ma tran nham lan cho bai toan phat hien (IoU 0.5, conf 0.25): hang = nhan that, cot = du doan; 'nen' = bo sot / bao nham."""
    import cv2
    from ultralytics import YOLO
    from src.validation.bootstrap_ci import iou_matrix, load_gt

    gts = load_gt()
    cfgs = [("E0 (640)", "e0_s42", 640, False), ("E2 cuối (800 + TTA)", "e2_s42", 800, True)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    labs = ["helmet", "no helmet", "nền"]
    for ax, (title, w, sz, tta) in zip(axes, cfgs):
        m = YOLO(str(ROOT / "weights" / f"{w}.pt"))
        M = np.zeros((3, 3), int)
        for ip, gcls, gxy in gts:
            img = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR)
            r = m.predict(img, imgsz=sz, augment=tta, conf=0.25, iou=0.5, device=device, verbose=False)[0]
            pxy, pc = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            iou = iou_matrix(gxy, pxy)
            used_g, used_p = set(), set()
            pairs = sorted([(iou[i, j], i, j) for i in range(len(gxy)) for j in range(len(pxy)) if iou[i, j] >= 0.5], reverse=True)
            for _, i, j in pairs:
                if i in used_g or j in used_p:
                    continue
                used_g.add(i); used_p.add(j)
                M[gcls[i], pc[j]] += 1
            for i in range(len(gxy)):
                if i not in used_g:
                    M[gcls[i], 2] += 1
            for j in range(len(pxy)):
                if j not in used_p:
                    M[2, pc[j]] += 1
        ax.imshow(M, cmap="Blues")
        for i in range(3):
            for j in range(3):
                if i == 2 and j == 2:
                    continue
                ax.text(j, i, str(M[i, j]), ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black")
        ax.set_xticks(range(3), labs)
        ax.set_yticks(range(3), labs)
        ax.set_xlabel("dự đoán")
        ax.set_ylabel("nhãn thật")
        ax.set_title(title, fontsize=10)
        print(title, M.tolist())
    fig.suptitle("Ma trận nhầm lẫn trên test (75 ảnh / 88 box), IoU 0.5, conf 0.25", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_confusion.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cases", action="store_true")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_ladder()
    fig_curves()
    fig_inference()
    fig_robustness()
    if not args.no_cases:
        fig_cases(args.device)
        fig_confusion(args.device)
    print("->", OUT)


if __name__ == "__main__":
    main()
