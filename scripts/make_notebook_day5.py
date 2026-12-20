"""Sinh notebooks/Helmet_Colab_ngay5_bo_sung.ipynb: thi nghiem BO SUNG de va cac diem yeu trong phan han che cua bao cao.

Chay:
    python scripts/make_notebook_day5.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_notebook as base  # noqa: E402  (tai su dung phan Mount/cai dat/tao data yaml + HELPER_CODE)

md, code, HELPER_CODE = base.md, base.code, base.HELPER_CODE
setup_cells = base.cells[1:7]  # 1. Mount Drive  2. Cai thu vien  3. Tao data yaml

# helmet_colab.zip (dong goi ngay 18-19/12) CHUA co src/bootstrap_ci.py -> nhung san ma nguon vao notebook de khong phai upload lai zip
import base64  # noqa: E402
BOOT_B64 = base64.b64encode((ROOT / "src" / "bootstrap_ci.py").read_bytes()).decode()

cells = [
    md("""
# Ngày 5 — Thí nghiệm bổ sung để vá các điểm yếu của phần cải tiến

Mục tiêu: trả lời các câu hỏi mà giảng viên có thể hỏi và đang được ghi là **hạn chế** trong báo cáo (mục 5.7, 5.13–5.15 / Chương 6).

| Phần | Việc | Trả lời câu hỏi | GPU T4 | Ưu tiên |
|---|---|---|---|---|
| A | Quét suy luận **E0 + TTA** đủ 3 seed, bootstrap **E2+TTA vs E0+TTA** | Lợi ích của TTA/800 px có chỉ nhờ TTA không? So sánh có công bằng không? | ~25' (không train) | **1 (rẻ nhất)** |
| B | **E12** (E2 + chỉ phép biến dạng hình học) và **E13** (E3 bỏ phép hình học) | Có đúng là xoay/shear làm khung kém khít khiến E3 thua không? | ~55' | **2** |
| C | Thêm seed 0, 1 cho **E3** và **E11** | Kết luận "thua E2" có vững khi có 3 seed không? | ~100' | 3 |
| D | **E5** = YOLOv8m (seed 42) | Mô hình lớn hơn có tốt hơn không? | ~50–70' | 4 |
| E | Tổng hợp, sinh `docs/results/day5_findings.md`, backup | Số liệu để sửa báo cáo | ~2' | — |

**Quy tắc (giữ nguyên như các ngày trước):** mỗi thí nghiệm chỉ đổi một biến so với cấu hình nền; không chọn gì theo điểm test; kết quả âm vẫn được ghi lại;
mọi ô tự backup lên Drive và tự bỏ qua nếu đã có kết quả (chạy lại an toàn khi runtime bị ngắt).

**Cách dùng:** bật GPU (Runtime → T4) → chạy Phần 1–3 → chạy ô "Chọn phần cần chạy" → chạy các Phần A→E. Nếu sắp hết quota, chỉ cần chạy **A và B** rồi **E**.

**Mặc định hiện tại cho ~2 tiếng GPU:** `RUN_A = True`, `RUN_B = True`, `RUN_C = False`, `RUN_D = False` (≈ 10' cài đặt + 25' + 55' + 2' ≈ 90', còn dư ~30'). Phần C và D bật lại ở lần có thêm quota; ô nào đã có kết quả sẽ tự bỏ qua.
"""),
] + setup_cells + [
    md("## 4. Chuẩn bị: hàm dùng chung và kiểm tra weights cần có"),
    code(HELPER_CODE + """
import yaml, pandas as pd
from IPython.display import Markdown, display

DATA = 'configs/data_v2c_resolved.yaml'   # dữ liệu cấu hình thắng (v2c)

need = ['weights/e0_s42.pt', 'weights/e0_s0.pt', 'weights/e0_s1.pt',
        'weights/e2_s42.pt', 'weights/e2_s0.pt', 'weights/e2_s1.pt']
for f in need + ['configs/data_v2a_resolved.yaml', 'configs/data_v2c_resolved.yaml']:
    print(('OK   ' if os.path.exists(f) else 'THIẾU'), f)
missing = [f for f in need if not os.path.exists(f)]
if missing:
    print('\\n>>> Thiếu weights. Upload các file này vào', os.path.join(BACKUP, 'weights'), 'rồi chạy lại Phần 1:', missing)

def write_cfg(name, base_exp, notes, **override):
    # Tạo configs/exp/<name>.yaml từ cấu hình nền, chỉ ghi đè các tham số nêu ra
    cfg = yaml.safe_load(open(f'configs/exp/{base_exp}.yaml', encoding='utf-8'))
    cfg.update(override)
    cfg['notes'] = notes
    with open(f'configs/exp/{name}.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print('[cfg]', name, '=', base_exp, '+', override)
"""),
    md("### Chọn phần cần chạy (đặt `False` để bỏ qua phần nào hết quota)"),
    code("""
RUN_A = True    # quét E0 + TTA (không train, rẻ nhất)
RUN_B = True    # E12, E13: tách riêng phép hình học (2 lần train)
RUN_C = False   # E3, E11 thêm seed 0 và 1 (4 lần train, ~100'); chỉ bật khi còn > 2 tiếng quota
RUN_D = False   # E5 = YOLOv8m (1 lần train, lâu; bật nếu còn quota)
"""),
    md("""
## Phần A — E0 + TTA đủ 3 seed (không train lại)

**Vấn đề:** báo cáo ghi lợi ích của TTA trên baseline chỉ đo được ở 1 seed, nên "E2 + TTA vs E0 + TTA" chưa so sánh được đủ 3 seed.
Ô dưới quét imgsz 640/800/960 × TTA cho E0 seed 0 và 1 (seed 42 đã có ở `docs/eval/e6_e0_sweep`), rồi so sánh với E2 (3 seed) và chạy bootstrap cặp.
"""),
    code("""
if RUN_A:
    sweep_once('e0_s0_sweep', 'weights/e0_s0.pt')
    sweep_once('e0_s1_sweep', 'weights/e0_s1.pt')

    def load(tags, split='test'):
        rows = []
        for t in tags:
            p = f'docs/eval/{t}/sweep.csv'
            if os.path.exists(p):
                d = pd.read_csv(p); d['run'] = t; rows.append(d[d.split == split])
        return pd.concat(rows) if rows else None

    e0 = {'test': load(['e6_e0_sweep', 'e0_s0_sweep', 'e0_s1_sweep']), 'val': load(['e6_e0_sweep', 'e0_s0_sweep', 'e0_s1_sweep'], 'val')}
    e2tags = [t for t in ['final_e2_s42', 'final_e2_s0', 'final_e2_s1'] if os.path.exists(f'docs/eval/{t}/sweep.csv')]
    e2 = {'test': load(e2tags), 'val': load(e2tags, 'val')}
    out = []
    for name, dd in (('E0', e0), ('E2', e2)):
        for split in ('val', 'test'):
            d = dd[split]
            if d is None: continue
            g = d.groupby(['imgsz', 'tta'])['map50_95'].agg(['mean', 'std', 'count']).round(4).reset_index()
            g.insert(0, 'split', split); g.insert(0, 'mô hình', name); out.append(g)
    tab = pd.concat(out)
    display(tab[tab['split'] == 'test'])
    tab.to_csv('docs/results/day5_e0_vs_e2_tta.csv', index=False)
    t = tab[(tab['split'] == 'test') & (tab.imgsz == 800)].pivot(index='tta', columns='mô hình', values='mean')
    print('\\nTest mAP50-95 ở 800 px (TB 3 seed):'); display(t)
    if {'E0', 'E2'} <= set(t.columns):
        print(f'TTA đóng góp cho E0: {t.loc[1, "E0"] - t.loc[0, "E0"]:+.4f} | cho E2: {t.loc[1, "E2"] - t.loc[0, "E2"]:+.4f}')
        print(f'E2 - E0 khi CÙNG bật TTA ở 800 px: {t.loc[1, "E2"] - t.loc[1, "E0"]:+.4f}')
        print(f'E2 - E0 khi CÙNG tắt TTA ở 800 px: {t.loc[0, "E2"] - t.loc[0, "E0"]:+.4f}')
"""),
    md("Bootstrap cặp: **E2 + TTA** vs **E0 + TTA** (cùng 800 px, cùng TTA, 3 seed mỗi bên). File kết quả chính `bootstrap.md` được giữ nguyên."),
    code("""
import base64
if RUN_A and not os.path.exists('src/bootstrap_ci.py'):
    # Bản zip trên Drive chưa có file này -> ghi ra từ mã nhúng sẵn trong notebook
    open('src/bootstrap_ci.py', 'wb').write(base64.b64decode('__BOOT_B64__'))
    print('[bổ sung] đã tạo src/bootstrap_ci.py')

if RUN_A:
    main_md, main_js = 'docs/results/bootstrap.md', 'docs/results/bootstrap.json'
    for f in (main_md, main_js):
        if os.path.exists(f): shutil.copy2(f, f + '.main')
    run(f'python -m src.bootstrap_ci --a e2_s42:800:tta e2_s0:800:tta e2_s1:800:tta '
        f'--b e0_s42:800:tta e0_s0:800:tta e0_s1:800:tta --device {DEVICE}')
    for f, new in ((main_md, 'docs/results/bootstrap_e2tta_vs_e0tta.md'), (main_js, 'docs/results/bootstrap_e2tta_vs_e0tta.json')):
        if os.path.exists(f): shutil.copy2(f, new)
        if os.path.exists(f + '.main'): shutil.copy2(f + '.main', f)   # khôi phục kết quả chính
    display(Markdown(open('docs/results/bootstrap_e2tta_vs_e0tta.md', encoding='utf-8').read()))
    backup()
""".replace('__BOOT_B64__', BOOT_B64)),
    md("""
## Phần B — Kiểm chứng giả thuyết "phép biến dạng hình học làm khung nhãn kém khít" (E3)

Báo cáo giải thích E3 thua E2 (0.582 vs 0.600) vì xoay/shear làm khung ngoại tiếp phình to → khung nhãn lỏng → mAP50-95 giảm; đây mới là **giả thuyết**.
Hai thí nghiệm, mỗi cái chỉ đổi **một nhóm** so với cấu hình nền:

| ID | Nền | Thay đổi | Nếu giả thuyết đúng |
|---|---|---|---|
| `e12_geo` | E2 | chỉ thêm `degrees 10, shear 2, perspective 0.0005` | thấp hơn E2 rõ (≈ −0.02) |
| `e13_nogeo` | E3 | bỏ `degrees, shear, perspective` (giữ mosaic .8, mixup .1, scale .6, translate .15) | **không thua** E2 (≈ E2 hoặc hơn) |

Cách đọc: nếu cả hai đều như dự đoán → giả thuyết được ủng hộ. Nếu E13 vẫn thua E2 → thủ phạm là mixup/scale/translate hoặc chính việc giảm mosaic; ghi lại đúng như kết quả.
"""),
    code("""
if RUN_B:
    write_cfg('e12_geo', 'e2', 'E12: E2 + chi phep hinh hoc (degrees 10, shear 2, perspective 0.0005)',
              degrees=10.0, shear=2.0, perspective=0.0005)
    write_cfg('e13_nogeo', 'e3', 'E13: E3 bo phep hinh hoc (degrees 0, shear 0, perspective 0)',
              degrees=0.0, shear=0.0, perspective=0.0)
    train_once('e12_geo', DATA)
    train_once('e13_nogeo', DATA)
    analyze_once('e12', 'weights/e12_geo_s42.pt', 800)
    analyze_once('e13', 'weights/e13_nogeo_s42.pt', 800)

    df = pd.read_csv('results/experiments.csv')
    s42 = df[df.seed == 42].drop_duplicates('exp', keep='last').set_index('exp')
    ref = s42.loc['e2', 'map50_95']
    rows = []
    for exp, desc in [('e2', 'nền: E2'), ('e3', 'E3 đầy đủ (mosaic .8 + mixup + scale + translate + hình học)'),
                      ('e12_geo', 'E2 + chỉ hình học'), ('e13_nogeo', 'E3 bỏ hình học')]:
        if exp in s42.index:
            r = s42.loc[exp]
            rows.append([exp, desc, round(r.map50_95, 4), round(r.map50_95 - ref, 4), round(r.map50, 4),
                         round(r.map50_95_helmet, 4), round(r.map50_95_nohelmet, 4)])
    tabB = pd.DataFrame(rows, columns=['exp', 'mô tả', 'mAP50-95', 'Δ so với E2', 'mAP50', 'helmet', 'no helmet'])
    display(tabB)
    tabB.to_csv('docs/results/day5_ablation_geometry.csv', index=False)
    if {'e12_geo', 'e13_nogeo'} <= set(s42.index):
        d12 = s42.loc['e12_geo', 'map50_95'] - ref; d13 = s42.loc['e13_nogeo', 'map50_95'] - ref
        sup = d12 < -0.01 and d13 > -0.01
        print(f'E12 - E2 = {d12:+.4f} | E13 - E2 = {d13:+.4f}')
        print('>>> Giả thuyết hình học', 'ĐƯỢC ỦNG HỘ' if sup else 'KHÔNG được ủng hộ rõ (xem phân tích; ngưỡng 0.01 ~ dao động seed 0.016, 1 seed chỉ là xu hướng)')
    backup()
"""),
    md("""
## Phần C — Thêm seed cho E3 và E11

Báo cáo nói kết luận bác bỏ dựa trên 1 seed chỉ là xu hướng (độ lệch chuẩn giữa seed 0.016 ≈ chênh −0.019). Chạy seed 0 và 1 cho E3 và E11 (data v2c, như E2)
để có 3 seed mỗi cấu hình, so sánh **theo cặp seed** với E2.
"""),
    code("""
if RUN_C:
    for exp in ['e3', 'e11_yolo11s']:
        for seed in (0, 1):
            train_once(exp, DATA, seed=seed)
    df = pd.read_csv('results/experiments.csv')
    df = df[df.data.str.contains('v2c')].drop_duplicates(['exp', 'seed'], keep='last')
    pv = df[df.exp.isin(['e2', 'e3', 'e11_yolo11s'])].pivot(index='seed', columns='exp', values='map50_95').round(4)
    display(pv)
    summ = pv.agg(['mean', 'std', 'count']).round(4); display(summ)
    for exp in ['e3', 'e11_yolo11s']:
        if exp in pv and pv[exp].notna().sum() >= 2:
            d = (pv[exp] - pv['e2']).dropna()
            print(f'{exp} - E2 theo từng seed: {d.round(4).to_dict()} | TB {d.mean():+.4f} | số seed E2 thắng: {(d < 0).sum()}/{len(d)}')
    pv.to_csv('docs/results/day5_e3_e11_3seed.csv')
    backup()
"""),
    md("""
## Phần D — E5: YOLOv8m (tùy chọn, lâu)

`configs/exp/e5.yaml` = E2 nhưng đổi sang YOLOv8m (batch 6). Nếu hết bộ nhớ GPU, đổi `override` bên dưới thành `'batch=4'`.
Đây là thí nghiệm mà báo cáo ghi "dự định nhưng chưa chạy".
"""),
    code("""
if RUN_D:
    train_once('e5', DATA)
    analyze_once('e5', 'weights/e5_s42.pt', 800)
    df = pd.read_csv('results/experiments.csv')
    s42 = df[df.seed == 42].drop_duplicates('exp', keep='last').set_index('exp')
    for exp in ['e2', 'e5']:
        if exp in s42.index:
            r = s42.loc[exp]; print(f'{exp}: mAP50-95={r.map50_95:.4f} mAP50={r.map50:.4f} | train {r.train_minutes} phút')
    if 'e5' in s42.index:
        print(f'E5 - E2 = {s42.loc["e5","map50_95"] - s42.loc["e2","map50_95"]:+.4f}  (quy tắc: giữ nếu hơn > 0.01)')
    backup()
"""),
    md("## Phần E — Tổng hợp và lưu kết quả"),
    code("""
df = pd.read_csv('results/experiments.csv').drop_duplicates(['exp', 'seed', 'data'], keep='last')
cols = ['map50_95', 'map50', 'map50_95_helmet', 'map50_95_nohelmet', 'train_minutes']
tab = df.groupby('exp')[cols].agg(['mean', 'std', 'count']).round(4)
display(tab)

lines = ['# Ngày 5 — Kết quả thí nghiệm bổ sung', '']
for name in ['day5_e0_vs_e2_tta.csv', 'day5_ablation_geometry.csv', 'day5_e3_e11_3seed.csv']:
    p = f'docs/results/{name}'
    if os.path.exists(p):
        lines += [f'## {name}', '', pd.read_csv(p).to_markdown(index=False), '']
if os.path.exists('docs/results/bootstrap_e2tta_vs_e0tta.md'):
    lines += ['## Bootstrap E2+TTA vs E0+TTA', '', open('docs/results/bootstrap_e2tta_vs_e0tta.md', encoding='utf-8').read()]
lines += ['## Tổng hợp theo cấu hình (mọi seed)', '', df.groupby('exp')[cols].mean().round(4).to_markdown()]
open('docs/results/day5_findings.md', 'w', encoding='utf-8').write('\\n'.join(lines))
print('Đã ghi docs/results/day5_findings.md')
backup()
print('''
Đưa vào báo cáo (file .docx của nhóm):
 - Phần A  -> mục 5.9 (TTA) và 5.15 + sửa hạn chế "TTA chỉ đo ở 1 seed" (Chương 6.2).
 - Phần B  -> mục 5.4 (giả thuyết hình học) và 5.7 (đoạn "Chống overfit").
 - Phần C  -> mục 5.7 ("Độ dao động giữa các seed"), Bảng tổng hợp kết quả.
 - Phần D  -> mục 5.5 (E5 đã chạy), hạn chế "chưa thử YOLOv8m".
Gửi lại cho Claude file docs/results/day5_findings.md (hoặc dán nội dung) để cập nhật báo cáo.
''')
"""),
]

nb = {
    "cells": cells,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}


def main() -> None:
    out = ROOT / "notebooks" / "Helmet_Colab_ngay5_bo_sung.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[notebook] {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
