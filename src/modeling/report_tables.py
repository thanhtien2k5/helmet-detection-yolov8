"""Tong hop results/experiments.csv thanh bang so sanh va bieu do cho bao cao.

Chay:
    python -m src.modeling.report_tables

Ket qua:
    docs/results/summary_table.md
    docs/results/summary_table.csv
    docs/results/compare_map.png
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..core.common import DOCS_DIR, EXPERIMENTS_CSV, fmt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(EXPERIMENTS_CSV))
    ap.add_argument("--out", default=str(DOCS_DIR / "results"))
    ap.add_argument(
        "--data",
        nargs="*",
        default=["data_v2a_resolved.yaml", "data_v2b_resolved.yaml", "data_v2c_resolved.yaml"],
        help="chi tong hop cac dong co cot data trong danh sach nay (v2a, v2b, v2c dung cung tap test 75 anh); truyen 'all' de lay tat ca",
    )
    args = ap.parse_args()

    src = Path(args.csv)
    if not src.exists():
        raise SystemExit(f"Chua co {src}. Hay chay train truoc.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    allowed = None if (not args.data or "all" in args.data) else set(args.data)
    rows: dict[tuple[str, str], dict] = {}
    skipped: set[str] = set()
    with open(src, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if allowed is not None and row.get("data", "") not in allowed:
                skipped.add(f"{row.get('exp', '')} (data={row.get('data', '')})")
                continue
            rows[(row["exp"], row["seed"])] = row
    if not rows:
        raise SystemExit(f"Khong co dong nao khop bo loc data={args.data} trong {src}")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for (exp, seed), row in rows.items():
        grouped[exp].append(row)

    def mean(exp, key):
        vals = []
        for r in grouped[exp]:
            try:
                vals.append(float(r[key]))
            except (TypeError, ValueError):
                pass
        return float(np.mean(vals)) if vals else float("nan")

    def std(exp, key):
        vals = []
        for r in grouped[exp]:
            try:
                vals.append(float(r[key]))
            except (TypeError, ValueError):
                pass
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    exps = sorted(grouped, key=lambda e: (mean(e, "map50_95") if not np.isnan(mean(e, "map50_95")) else -1))
    # Baseline co dinh la e0 (neu co); neu khong thi lay cau hinh co mAP50-95 thap nhat.
    baseline = "e0" if "e0" in grouped else (exps[0] if exps else None)
    base_map = mean(baseline, "map50_95") if baseline else float("nan")

    header = ["exp", "data", "seeds", "model", "imgsz", "epochs", "P", "R", "mAP50", "mAP50-95", "helmet P", "helmet R", "helmet mAP50-95", "d mAP50-95 vs baseline"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    csv_rows = []
    for exp in exps:
        r0 = grouped[exp][0]
        vals = {
            "exp": exp,
            "data": grouped[exp][0].get("data", "").replace("data_", "").replace("_resolved.yaml", ""),
            "seeds": len(grouped[exp]),
            "model": r0.get("model", ""),
            "imgsz": r0.get("imgsz", ""),
            "epochs": r0.get("epochs", ""),
            "precision": f"{mean(exp, 'precision'):.4f}",
            "recall": f"{mean(exp, 'recall'):.4f}",
            "map50": f"{mean(exp, 'map50'):.4f}",
            "map50_95": f"{mean(exp, 'map50_95'):.4f}" + (f" +- {std(exp, 'map50_95'):.4f}" if len(grouped[exp]) > 1 else ""),
            "p_helmet": f"{mean(exp, 'p_helmet'):.4f}",
            "r_helmet": f"{mean(exp, 'r_helmet'):.4f}",
            "map50_95_helmet": f"{mean(exp, 'map50_95_helmet'):.4f}",
            "delta": f"{mean(exp, 'map50_95') - base_map:+.4f}",
        }
        lines.append("| " + " | ".join(str(vals[k]) for k in ["exp", "data", "seeds", "model", "imgsz", "epochs", "precision", "recall", "map50", "map50_95", "p_helmet", "r_helmet", "map50_95_helmet", "delta"]) + " |")
        csv_rows.append(vals)

    with open(out / "summary_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    text = [
        "# Bang so sanh thi nghiem",
        "",
        f"Baseline: `{baseline}`.",
        "",
        *lines,
        "",
        "Ghi chu: moi dong la trung binh tren cac seed co trong experiments.csv; cot cuoi la chenh lech mAP50-95 so voi baseline.",
        "Chi gom cac thi nghiem danh gia tren cung tap test v2 (data_v2a / v2b / v2c co chung tap test 75 anh).",
    ]
    if skipped:
        text += [
            "",
            "Khong dua vao bang (khac tap test, chi de doi chieu): " + ", ".join(sorted(skipped)) + ". Xem trong `results/experiments.csv`.",
        ]
    (out / "summary_table.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    plt.figure(figsize=(max(6, 1.2 * len(exps)), 4))
    means = [mean(e, "map50_95") for e in exps]
    stds = [std(e, "map50_95") for e in exps]
    plt.bar(range(len(exps)), means, yerr=stds, capsize=4, color="#4c72b0")
    plt.xticks(range(len(exps)), exps, rotation=20, ha="right")
    plt.ylabel("mAP50-95 (test)")
    plt.title("So sanh cau hinh")
    plt.ylim(max(0, min(means) - 0.08), min(1.0, max(means) + 0.05))
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "compare_map.png")
    plt.close()

    print(f"[report] {out / 'summary_table.md'}")
    print(f"[report] {out / 'compare_map.png'}")


if __name__ == "__main__":
    main()
