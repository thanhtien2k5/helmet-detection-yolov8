"""Sinh notebooks/Helmet_Colab.ipynb (de sua noi dung de dang, khong sua tay JSON).

Chay:
    python scripts/make_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.strip("\n").splitlines(keepends=True),
    }


HELPER_CODE = """
# Hàm dùng chung (chạy lại ô này sau mỗi lần restart runtime)
import os, shutil, subprocess
os.chdir(PROJECT)

# Tự nhận thiết bị: có GPU thì dùng GPU 0, không thì CPU
import torch
DEVICE = '0' if torch.cuda.is_available() else 'cpu'
print('Thiết bị:', torch.cuda.get_device_name(0) if DEVICE == '0' else 'CPU (KHÔNG có GPU — chỉ nên chạy phân tích/quét suy luận, không train)')

def backup():
    os.makedirs(BACKUP, exist_ok=True)
    for name in ['runs', 'weights', 'results', 'docs', 'outputs']:
        src = os.path.join(PROJECT, name)
        if os.path.exists(src):
            shutil.copytree(src, os.path.join(BACKUP, name), dirs_exist_ok=True)
    print('[backup] đã copy runs/weights/results/docs/outputs ->', BACKUP)

def run(cmd):
    print('$', cmd)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise RuntimeError(f'Lệnh lỗi (exit {r.returncode}): {cmd}')

def train_once(exp, data, seed=42, override=''):
    # Train 1 lần; bỏ qua nếu weights đã có (an toàn khi chạy lại sau khi runtime bị ngắt)
    w = os.path.join(PROJECT, 'weights', f'{exp}_s{seed}.pt')
    if os.path.exists(w):
        print(f'[skip] đã có {w} — không train lại')
        return w
    # Đã có dòng kết quả trong experiments.csv (train ở phiên trước) nhưng thiếu weights: không train lại
    import csv as _csv
    _csv_path = os.path.join(PROJECT, 'results', 'experiments.csv')
    if os.path.exists(_csv_path) and any(r.get('exp') == exp and r.get('seed') == str(seed)
                                         for r in _csv.DictReader(open(_csv_path, encoding='utf-8'))):
        print(f'[skip] {exp} seed {seed} đã train (có trong experiments.csv) nhưng thiếu {w} — '
              f'không train lại. Cần weights thì upload file vào {BACKUP}/weights rồi chạy lại Phần 1.')
        return w
    if DEVICE == 'cpu':
        raise RuntimeError(f'Không có GPU: bỏ qua train {exp} (train trên CPU mất nhiều giờ). Đổi runtime sang GPU hoặc train trên máy có GPU.')
    ov = f' --override {override}' if override else ''
    run(f'python -m src.modeling.train --exp {exp} --data {data} --seed {seed} --device {DEVICE}{ov}')
    backup()
    return w

def sweep_once(tag, weights, imgsz_list='640 800 960'):
    # Quét imgsz x TTA, chọn trên valid v2c; bỏ qua nếu đã có kết quả
    if os.path.exists(f'docs/eval/{tag}/sweep.csv'):
        print(f'[skip] đã có docs/eval/{tag}/sweep.csv')
        return
    for f in [weights, 'configs/data_v2a_resolved.yaml', 'configs/data_v2c_resolved.yaml']:
        if not os.path.exists(f):
            raise FileNotFoundError(f'Thiếu {f} — chạy Phần 1 và Phần 3 trước')
    run(f'python -m src.modeling.sweep_infer --weights {weights} --data configs/data_v2a_resolved.yaml '
        f'--val-data configs/data_v2c_resolved.yaml --tag {tag} --imgsz {imgsz_list} --tta --device {DEVICE}')
    backup()

def analyze_once(tag, weights, imgsz):
    # Phân tích lỗi trên 75 ảnh test; bỏ qua nếu đã có report
    if os.path.exists(f'docs/eval/{tag}/report.md'):
        print(f'[skip] đã có docs/eval/{tag}/report.md')
        return
    if not os.path.exists(weights):
        print(f'[skip] chưa có {weights}')
        return
    run(f'python -m src.modeling.analyze --weights {weights} --tag {tag} --data {PROJECT}/data/processed/helmet_dataset_v2a --imgsz {imgsz} --conf 0.25 --device {DEVICE}')
    backup()
"""

BACKUP_CODE = """
import os, shutil
os.makedirs(BACKUP, exist_ok=True)
for name in ['runs', 'weights', 'results', 'docs', 'outputs']:
    src = os.path.join(PROJECT, name)
    if os.path.exists(src):
        shutil.copytree(src, os.path.join(BACKUP, name), dirs_exist_ok=True)

csv_path = os.path.join(PROJECT, 'results', 'experiments.csv')
if os.path.exists(csv_path):
    os.makedirs(os.path.join(BACKUP, 'results'), exist_ok=True)
    shutil.copy2(csv_path, os.path.join(BACKUP, 'results', 'experiments.csv'))
    n_rows = sum(1 for _ in open(csv_path, encoding='utf-8')) - 1
    print(f'experiments.csv: {n_rows} dòng')

runs = sorted(os.listdir(os.path.join(BACKUP, 'runs'))) if os.path.exists(os.path.join(BACKUP, 'runs')) else []
weights = sorted(os.listdir(os.path.join(BACKUP, 'weights'))) if os.path.exists(os.path.join(BACKUP, 'weights')) else []
print('runs:', runs)
print('weights:', weights)
print('Đã backup vào', BACKUP, '— chờ Drive đồng bộ xong rồi mới tải về')
"""

cells = [
    md("""
# Nhận diện mũ bảo hiểm — Notebook chạy trên Colab

**Chuẩn bị:** upload file `dist/helmet_colab.zip` lên Google Drive (mặc định để ở `MyDrive/LTTTNT/helmet_colab.zip`).
Bật GPU: **Runtime → Change runtime type → T4 GPU**.

**Quy tắc vàng**
1. Mỗi lần chỉ chạy **1 thí nghiệm** (một ô Train), xong thì chạy ô **Backup**.
2. Không sửa tham số hay nhãn dựa trên kết quả tập test.
3. Kết quả tự động ghi vào `results/experiments.csv`; báo cáo/phân tích lỗi vào `docs/eval/<tag>/`.

Thứ tự (bản chỉnh, xem `docs/IMPROVEMENT_PLAN.md`): **Ngày 1: E7 → E8 → E6 → chốt `DATA_BEST`** · Ngày 2: E2 → E3 → E10 · Ngày 3: E11 (+E5) → E9 3 seed · Ngày 4: phân tích + báo cáo.

Lưu ý từ kết quả E0: train loss vẫn giảm mạnh trong khi val loss đi ngang từ epoch ~70 → mô hình bị overfit;
vì vậy làm **dữ liệu (E7, E8) trước** để chốt bộ dữ liệu, rồi mới tới imgsz 800 (E2), tăng cường dữ liệu (E3), freeze backbone (E10), YOLO11s (E11); không kéo dài epoch (E1).
"""),
    md("## 1. Mount Drive, giải nén và khôi phục kết quả cũ\n\nChạy ô này 1 lần đầu mỗi phiên (kể cả khi runtime bị ngắt và mở lại). Ô này tự động gộp `results/experiments.csv` giữa bản trong zip và bản trong backup Drive, nên không mất dòng kết quả cũ."),
    code("""
from google.colab import drive
drive.mount('/content/drive')

import csv, os, shutil, subprocess

ZIP = '/content/drive/MyDrive/LTTTNT/helmet_colab.zip'      # <-- đổi nếu bạn để zip ở chỗ khác
DRIVE_ROOT = '/content/drive/MyDrive/LTTTNT'          # mọi thứ của dự án nằm trong thư mục này
BACKUP = f'{DRIVE_ROOT}/helmet_backup'                 # nơi backup kết quả
OLD_BACKUP = '/content/drive/MyDrive/helmet_backup'    # vị trí backup cũ (trước 2026-12-19)

# Gộp backup cũ vào LTTTNT: copy những file CHƯA có ở BACKUP (không ghi đè, không xóa bản cũ)
if os.path.exists(OLD_BACKUP):
    n_new = 0
    for dirpath, _, files in os.walk(OLD_BACKUP):
        for fn in files:
            src = os.path.join(dirpath, fn)
            dst = os.path.join(BACKUP, os.path.relpath(src, OLD_BACKUP))
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                n_new += 1
    print(f'Gộp backup cũ {OLD_BACKUP} -> {BACKUP}: {n_new} file mới')
PROJECT = '/content/helmet_project'

assert os.path.exists(ZIP), f'Không thấy {ZIP}. Hãy upload helmet_colab.zip lên Drive.'
subprocess.run(['unzip', '-q', '-o', ZIP, '-d', '/content'], check=True)

# Đọc experiments.csv có sẵn trong zip trước khi khôi phục backup
local_csv = os.path.join(PROJECT, 'results', 'experiments.csv')
local_rows, fields = [], None
if os.path.exists(local_csv):
    with open(local_csv, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        fields = r.fieldnames
        local_rows = list(r)

# Khôi phục runs/weights/results/outputs và báo cáo sinh ra trong docs (eval, results)
if os.path.exists(BACKUP):
    for name in ['runs', 'weights', 'results', 'outputs']:
        src = os.path.join(BACKUP, name)
        if os.path.exists(src):
            shutil.copytree(src, os.path.join(PROJECT, name), dirs_exist_ok=True)
    for name in ['eval', 'results']:
        src = os.path.join(BACKUP, 'docs', name)
        if os.path.exists(src):
            shutil.copytree(src, os.path.join(PROJECT, 'docs', name), dirs_exist_ok=True)

    # Gộp experiments.csv: hợp nhất 2 bản; trùng (exp, seed, data) thì lấy bản timestamp mới hơn
    backup_csv = os.path.join(BACKUP, 'results', 'experiments.csv')
    if os.path.exists(backup_csv):
        with open(backup_csv, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            fields = r.fieldnames or fields
            backup_rows = list(r)
        merged = {}
        for row in local_rows + backup_rows:
            key = (row.get('exp', ''), row.get('seed', ''), row.get('data', ''))
            old = merged.get(key)
            if old is None or (row.get('timestamp', '') or '') >= (old.get('timestamp', '') or ''):
                merged[key] = row
        rows = sorted(merged.values(), key=lambda r: r.get('timestamp', '') or '')
        os.makedirs(os.path.dirname(local_csv), exist_ok=True)
        with open(local_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    elif local_rows:
        # Backup khong co experiments.csv nhung co thu muc results: giu lai ban trong zip
        os.makedirs(os.path.dirname(local_csv), exist_ok=True)
        with open(local_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(local_rows)

n_rows = 0
if os.path.exists(local_csv):
    n_rows = sum(1 for _ in open(local_csv, encoding='utf-8')) - 1
print('PROJECT =', PROJECT)
print('experiments.csv:', n_rows, 'dong')
for w in ['weights/e0_s42.pt']:
    ok = os.path.exists(os.path.join(PROJECT, w))
    print(('OK   ' if ok else 'THIẾU'), w, '' if ok else '-> upload file này vào ' + os.path.join(BACKUP, 'weights') + ' rồi chạy lại ô này')
print(sorted(os.listdir(PROJECT)))
"""),
    md("## 2. Cài thư viện và kiểm tra GPU\n\nChạy lại ô này sau mỗi lần runtime bị ngắt / restart."),
    code("""
!pip install -q -U ultralytics
!nvidia-smi --query-gpu=name,memory.total --format=csv
import ultralytics, torch
print('ultralytics', ultralytics.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())
"""),
    md("## 3. Tạo data yaml với đường dẫn tuyệt đối của Colab\n\nChạy lại sau khi restart runtime. Ba dataset: v1 (gốc), v2a (chính thức), v2b (bỏ chân dung khỏi train + valid).\n`data_v2c` là cấu hình ghép: train của v2a, valid sạch của v2b, test của v2a (dùng cho E8 và để chọn siêu tham số trên valid sạch)."),
    code("""
%cd {PROJECT}
!python -m src.data.prepare_data --dataset {PROJECT}/data/raw/helmet_dataset_clean --out configs/data_v1_resolved.yaml
!python -m src.data.prepare_data --dataset {PROJECT}/data/processed/helmet_dataset_v2a --out configs/data_v2a_resolved.yaml
!python -m src.data.prepare_data --dataset {PROJECT}/data/processed/helmet_dataset_v2b --out configs/data_v2b_resolved.yaml
!python -m src.data.prepare_data --train-from {PROJECT}/data/processed/helmet_dataset_v2a/train --val-from {PROJECT}/data/processed/helmet_dataset_v2b/valid --test-from {PROJECT}/data/processed/helmet_dataset_v2a/test --out configs/data_v2c_resolved.yaml
"""),
    md("""
## 4A. NGÀY 1 — Thí nghiệm dữ liệu (E7, E8) + quét suy luận E6

Mục tiêu: chốt bộ dữ liệu **`DATA_BEST`** dùng cho mọi thí nghiệm ngày 2–3.

| Bước | ID | Data | Thay đổi so với E0 | T4 |
|---|---|---|---|---|
| 1 | `e7_data_v2b` | v2b | bỏ ảnh chân dung khỏi train + valid | ~15' |
| 2 | `e8_data_v2c` | v2c | chỉ thay valid bằng valid sạch (train vẫn v2a) | ~15' |
| 3 | E6 | — | E0: quét imgsz 640/800/960 × TTA, chọn trên valid v2c, không train | ~10' |
| 4 | — | — | phân tích lỗi E7, E8 + bảng so sánh + gợi ý `DATA_BEST` | ~5' |

Cách chạy: chạy lần lượt từng ô bên dưới (đã chạy Phần 1–3 trước). Mỗi ô **tự backup** lên Drive khi xong
và **tự bỏ qua** nếu weights đã có (an toàn khi runtime bị ngắt rồi chạy lại).
Cách đọc: E8 − E0 = hiệu ứng valid sạch (chọn checkpoint); E7 − E8 = hiệu ứng bỏ chân dung khỏi train.
"""),
    code(HELPER_CODE + """
for f in ['configs/data_v2a_resolved.yaml', 'configs/data_v2b_resolved.yaml', 'configs/data_v2c_resolved.yaml', 'weights/e0_s42.pt']:
    print(('OK   ' if os.path.exists(f) else 'THIẾU'), f)
"""),
    md("### Bước 1 — E7: dữ liệu v2b (bỏ chân dung khỏi train + valid)"),
    code("""
W_E7 = train_once('e7_data_v2b', 'configs/data_v2b_resolved.yaml')
"""),
    md("### Bước 2 — E8: valid sạch v2c (train vẫn v2a)"),
    code("""
W_E8 = train_once('e8_data_v2c', 'configs/data_v2c_resolved.yaml')
"""),
    md("### Bước 3 — E6: quét suy luận trên E0 (imgsz × TTA, chọn theo valid v2c)"),
    code("""
sweep_once('e6_e0_sweep', 'weights/e0_s42.pt')
from IPython.display import Markdown, display
display(Markdown(open('docs/eval/e6_e0_sweep/sweep.md', encoding='utf-8').read()))
"""),
    md("### Bước 4 — Phân tích lỗi E7, E8 (cùng 75 ảnh test) và gợi ý `DATA_BEST`"),
    code("""
analyze_once('e7', 'weights/e7_data_v2b_s42.pt', 640)
analyze_once('e8', 'weights/e8_data_v2c_s42.pt', 640)

import pandas as pd
df = pd.read_csv('results/experiments.csv')
df = df[df['exp'].isin(['e0', 'e7_data_v2b', 'e8_data_v2c'])]
cols = ['precision', 'recall', 'map50', 'map50_95', 'map50_95_helmet', 'map50_95_nohelmet']
tab = df.groupby('exp')[cols].agg(['mean', 'std', 'count']).round(4)
display(tab)

e0 = df[df.exp == 'e0']['map50_95'].mean()
s42 = df[df.seed == 42].set_index('exp')['map50_95']
print(f'E0 mean (3 seed) mAP50-95 = {e0:.4f}')
for exp in ['e7_data_v2b', 'e8_data_v2c']:
    if exp in s42:
        print(f'{exp:14s} seed42 = {s42[exp]:.4f}   delta vs E0 mean = {s42[exp] - e0:+.4f}')
if 'e8_data_v2c' in s42:
    print(f'Hiệu ứng valid sạch     (E8 - E0) = {s42["e8_data_v2c"] - e0:+.4f}')
if 'e7_data_v2b' in s42 and 'e8_data_v2c' in s42:
    print(f'Hiệu ứng bỏ chân dung train (E7 - E8) = {s42["e7_data_v2b"] - s42["e8_data_v2c"]:+.4f}')

# Quy tắc chốt (docs/IMPROVEMENT_PLAN.md): hơn E0 > 0.01 thì chọn; nếu không, vẫn ưu tiên valid sạch.
cand = {'e8_data_v2c': 'configs/data_v2c_resolved.yaml', 'e7_data_v2b': 'configs/data_v2b_resolved.yaml'}
avail = {k: s42[k] for k in cand if k in s42}
if avail:
    best = max(avail, key=avail.get)
    why = 'hơn E0 > 0.01' if avail[best] - e0 > 0.01 else 'chênh ≤ 0.01 → ưu tiên valid sạch (cùng miền với test)'
    print(f'\\n>>> GỢI Ý DATA_BEST = {cand[best]}  ({best}: {why})')
"""),
    md("""
### Chốt `DATA_BEST`

Xem bảng + phân tích lỗi (`docs/eval/e7/report.md`, `docs/eval/e8/report.md`, nhất là dòng **small**) rồi sửa dòng dưới theo gợi ý.
Ghi kết luận vào báo cáo trước khi sang ngày 2. Nếu kết quả sát nhau (< 0.01), có thể chạy thêm seed 0 cho E7/E8 ở Phần 6.
"""),
    code("""
DATA_BEST = 'configs/data_v2c_resolved.yaml'   # <-- sửa theo gợi ý ở trên (v2c hoặc v2b)
print('DATA_BEST =', DATA_BEST)
"""),
    md("""
## 4B. NGÀY 2 — Chống overfit trên nền E2 (data v2c, imgsz 800)

Kết quả ngày 1 (`docs/results/day1_findings.md`): **D\\* = v2c**, cấu hình thắng = **E2 (0.6004)**.
E2 còn overfit (train box loss 0.40 vs val 0.89) → ngày 2 thử 2 cách chống overfit, mỗi cách **chỉ đổi một biến so với E2**.

| Bước | Việc | Thay đổi so với E2 | T4 |
|---|---|---|---|
| 1 | phân tích lỗi E2 | — (xem nhóm box nhỏ có cải thiện không) | ~2' |
| 2 | **E3** (`e3`) | aug tuned: mosaic .8, mixup .1, scale .6, translate .15, degrees 10, shear 2, perspective .0005 | ~25–40' |
| 3 | **E10** (`e10_freeze`) | `freeze: 10` (đóng băng backbone), chạy với `--override imgsz=800 batch=10` | ~15–25' |
| 4 | phân tích lỗi E3, E10 | — | ~4' |
| 5 | quét suy luận E2 | imgsz 640/800/960 × TTA, chọn trên valid v2c | ~5' |
| 6 | bảng so sánh + gợi ý cấu hình thắng | | — |

Chạy lần lượt (đã chạy Phần 1–3). Mỗi ô tự backup và tự bỏ qua nếu đã có kết quả.
Quy tắc: thí nghiệm nào hơn E2 > 0.01 mAP50-95 thì thành cấu hình thắng mới; nếu không thì giữ E2.
"""),
    code(HELPER_CODE + """
DATA_BEST = 'configs/data_v2c_resolved.yaml'   # chốt từ ngày 1
for f in [DATA_BEST, 'weights/e2_s42.pt', 'weights/e8_data_v2c_s42.pt']:
    print(('OK   ' if os.path.exists(f) else 'THIẾU'), f)
"""),
    md("### Bước 1 — Phân tích lỗi E2"),
    code("""
analyze_once('e2', 'weights/e2_s42.pt', 800)
from IPython.display import Markdown, display
display(Markdown(open('docs/eval/e2/report.md', encoding='utf-8').read()))
"""),
    md("### Bước 2 — E3: E2 + augmentation tuned"),
    code("""
W_E3 = train_once('e3', DATA_BEST)
"""),
    md("### Bước 3 — E10: E2 + đóng băng backbone (freeze 10)"),
    code("""
W_E10 = train_once('e10_freeze', DATA_BEST, override='imgsz=800 batch=10')
"""),
    md("### Bước 4 — Phân tích lỗi E3, E10"),
    code("""
analyze_once('e3', 'weights/e3_s42.pt', 800)
analyze_once('e10', 'weights/e10_freeze_s42.pt', 800)
"""),
    md("### Bước 5 — Quét suy luận cho E2 (imgsz × TTA, chọn theo valid v2c)"),
    code("""
sweep_once('e2_sweep', 'weights/e2_s42.pt')
display(Markdown(open('docs/eval/e2_sweep/sweep.md', encoding='utf-8').read()))
"""),
    md("### Bước 6 — Bảng so sánh ngày 2 và gợi ý cấu hình thắng"),
    code("""
import pandas as pd
df = pd.read_csv('results/experiments.csv')
df = df.drop_duplicates(subset=['exp', 'seed'], keep='last')
order = ['e0', 'e8_data_v2c', 'e2', 'e3', 'e10_freeze']
d = df[df.exp.isin(order)].copy()
cols = ['imgsz', 'precision', 'recall', 'map50', 'map50_95', 'map50_95_helmet', 'map50_95_nohelmet', 'train_minutes']
tab = d.groupby('exp')[cols].mean().reindex([e for e in order if e in set(d.exp)]).round(4)
ref = tab.loc['e2', 'map50_95'] if 'e2' in tab.index else float('nan')
tab['delta_vs_E2'] = (tab['map50_95'] - ref).round(4)
display(tab)

# Nhóm box nhỏ / vừa / lớn tại conf 0.25 (từ src.modeling.analyze)
rows = []
for tag in ['e0', 'e8', 'e2', 'e3', 'e10']:
    f = f'docs/eval/{tag}/per_size.csv'
    if os.path.exists(f):
        ps = pd.read_csv(f).set_index('bucket')
        for b in ps.index:
            rows.append({'tag': tag, 'bucket': b, 'TP': ps.loc[b, 'tp'], 'FP': ps.loc[b, 'fp'], 'FN': ps.loc[b, 'fn'],
                         'P': round(ps.loc[b, 'precision'], 3), 'R': round(ps.loc[b, 'recall'], 3)})
if rows:
    display(pd.DataFrame(rows).pivot(index='tag', columns='bucket', values=['P', 'R', 'FP', 'FN']))

cands = {e: tab.loc[e, 'map50_95'] for e in ['e3', 'e10_freeze'] if e in tab.index}
if cands:
    best = max(cands, key=cands.get)
    if cands[best] - ref > 0.01:
        print(f'\\n>>> CẤU HÌNH THẮNG MỚI: {best} ({cands[best]:.4f}, +{cands[best] - ref:.4f} so với E2)')
    else:
        print(f'\\n>>> GIỮ E2 ({ref:.4f}); tốt nhất ngày 2 là {best} ({cands[best]:.4f}, {cands[best] - ref:+.4f}) — chưa vượt ngưỡng 0.01')
"""),
    md("""
Sau khi chạy xong ngày 2: tải `MyDrive/LTTTNT/helmet_backup` về, đặt vào `archive/backups/` như ngày 1.
"""),
    md("""
## 4C. NGÀY 3 — Kiến trúc, E3b và chốt cấu hình cuối (E9)

Kết quả ngày 2 (`docs/results/day2_findings.md`): **giữ E2 (v2c, 800) = 0.6004**; E3 −0.019 (chưa hội tụ), E10 −0.044.

| Bước | Việc | Thay đổi | T4 |
|---|---|---|---|
| 1 | **E11** (`e11_yolo11s`) | E2 nhưng YOLOv8s → YOLO11s | ~25' |
| 2 | **E3b** (`e3b_150ep`, bật/tắt bằng `RUN_E3B`) | E3 + 150 epoch (chỉ đổi epoch so với E3) | ~40' |
| 3 | E5 (`e5`, mặc định TẮT `RUN_E5`) | E2 nhưng YOLOv8m, batch 6 | ~60–90' |
| 4 | phân tích lỗi các thí nghiệm mới | | ~4' |
| 5 | **chọn cấu hình thắng** | hơn E2 > 0.01 thì thay, không thì giữ E2 | — |
| 6 | **E9**: seed 0, 1 cho cấu hình thắng | | ~50' |
| 7 | quét suy luận trên **cả 3 seed**, chọn theo trung bình valid | quy tắc hòa < 0.005 → imgsz nhỏ / không TTA | ~5' |
| 8 | bảng tổng kết | | — |

Chạy lần lượt (đã chạy Phần 1–3, bỏ qua 4A, 4B). Mỗi ô tự backup và tự bỏ qua nếu đã có kết quả.

**Chạy song song 2 tài khoản:** cùng lúc mở tài khoản phụ chạy Phần 4D (seed 0, 1 của E2). Ở tài khoản này chạy Bước 1–5,
rồi chờ có `seeds_e2.zip` và chạy Bước 5b trước Bước 6.
"""),
    code(HELPER_CODE + """
DATA_BEST = 'configs/data_v2c_resolved.yaml'
# override để áp thí nghiệm lên nền E2 (imgsz 800)
OVR = {'e2': '', 'e11_yolo11s': 'imgsz=800 batch=10', 'e3b_150ep': '', 'e5': ''}
for f in [DATA_BEST, 'weights/e2_s42.pt', 'configs/exp/e11_yolo11s.yaml', 'configs/exp/e3b_150ep.yaml']:
    print(('OK   ' if os.path.exists(f) else 'THIẾU'), f)
"""),
    md("### Bước 1 — E11: YOLO11s trên nền E2"),
    code("""
W_E11 = train_once('e11_yolo11s', DATA_BEST, override=OVR['e11_yolo11s'])
"""),
    md("### Bước 2 — E3b: E3 + 150 epoch (đặt `RUN_E3B = False` để bỏ qua)"),
    code("""
RUN_E3B = True
if RUN_E3B:
    W_E3B = train_once('e3b_150ep', DATA_BEST)
"""),
    md("### Bước 3 — E5: YOLOv8m (tùy chọn, chỉ bật nếu còn quota GPU)"),
    code("""
RUN_E5 = False
if RUN_E5:
    W_E5 = train_once('e5', DATA_BEST)
"""),
    md("### Bước 4 — Phân tích lỗi E11, E3b, E5"),
    code("""
analyze_once('e11', 'weights/e11_yolo11s_s42.pt', 800)
analyze_once('e3b', 'weights/e3b_150ep_s42.pt', 800)
analyze_once('e5', 'weights/e5_s42.pt', 800)
"""),
    md("### Bước 5 — Chọn cấu hình thắng"),
    code("""
import pandas as pd
from IPython.display import Markdown, display
df = pd.read_csv('results/experiments.csv').drop_duplicates(subset=['exp', 'seed'], keep='last')
s42 = df[df.seed == 42].set_index('exp')
order = ['e0', 'e8_data_v2c', 'e2', 'e3', 'e10_freeze', 'e3b_150ep', 'e11_yolo11s', 'e5']
cols = ['imgsz', 'precision', 'recall', 'map50', 'map50_95', 'map50_95_helmet', 'map50_95_nohelmet', 'train_minutes']
tab = s42.reindex([e for e in order if e in s42.index])[cols].round(4)
ref = tab.loc['e2', 'map50_95']
tab['delta_vs_E2'] = (tab['map50_95'] - ref).round(4)
display(tab)

cands = {e: tab.loc[e, 'map50_95'] for e in ['e11_yolo11s', 'e3b_150ep', 'e5'] if e in tab.index}
WINNER = 'e2'
if cands:
    best = max(cands, key=cands.get)
    if cands[best] - ref > 0.01:
        WINNER = best
    print(f'Tốt nhất ngày 3: {best} = {cands[best]:.4f} ({cands[best] - ref:+.4f} so với E2)')
print(f'\\n>>> CẤU HÌNH THẮNG: WINNER = {WINNER!r}  (sửa tay dòng dưới nếu muốn)')
"""),
    code("""
# WINNER = 'e2'      # <-- bỏ comment để chọn tay
print('WINNER =', WINNER, '| override =', OVR.get(WINNER, '') or '(không)')
"""),
    md("""
### Bước 5b — Nhập seed 0, 1 đã train ở máy phụ (Phần 4D, tài khoản Colab thứ hai)

Đặt file `seeds_<WINNER>.zip` (tải từ Drive của tài khoản phụ) vào **`MyDrive/LTTTNT/`** của tài khoản này rồi chạy ô dưới.
Ô này chỉ thêm file chưa có (không ghi đè) và gộp dòng vào `results/experiments.csv`.
Không có zip thì Bước 6 tự train seed 0, 1 ở đây như bình thường.
"""),
    code("""
import csv, glob, tempfile, zipfile
SEEDS_ZIP = f'{DRIVE_ROOT}/seeds_{WINNER}.zip'
if not os.path.exists(SEEDS_ZIP):
    print(f'Chưa có {SEEDS_ZIP} — Bước 6 sẽ tự train seed 0, 1 ở tài khoản này.')
    print('Các zip seed đang có:', glob.glob(f'{DRIVE_ROOT}/seeds_*.zip') or '(không)')
else:
    tmp = tempfile.mkdtemp()
    zipfile.ZipFile(SEEDS_ZIP).extractall(tmp)
    n_new = 0
    for dirpath, _, files in os.walk(tmp):
        for fn in files:
            src = os.path.join(dirpath, fn)
            rel = os.path.relpath(src, tmp)
            if rel == 'seeds_rows.csv':
                continue
            dst = os.path.join(PROJECT, rel)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                n_new += 1
    # gộp dòng kết quả: trùng (exp, seed, data) thì giữ bản timestamp mới hơn
    csv_path = 'results/experiments.csv'
    with open(csv_path, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f); fields = r.fieldnames; rows = list(r)
    with open(os.path.join(tmp, 'seeds_rows.csv'), newline='', encoding='utf-8') as f:
        new_rows = list(csv.DictReader(f))
    merged = {}
    for row in rows + new_rows:
        k = (row.get('exp', ''), row.get('seed', ''), row.get('data', ''))
        if k not in merged or (row.get('timestamp', '') or '') >= (merged[k].get('timestamp', '') or ''):
            merged[k] = {c: row.get(c, '') for c in fields}
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        w.writerows(sorted(merged.values(), key=lambda r: r.get('timestamp', '') or ''))
    print(f'Đã nhập {n_new} file và {len(new_rows)} dòng kết quả từ {SEEDS_ZIP}')
    for SEED in (0, 1):
        wts = f'weights/{WINNER}_s{SEED}.pt'
        print(('OK   ' if os.path.exists(wts) else 'THIẾU'), wts)
    backup()
"""),
    md("### Bước 6 — E9: seed 0 và 1 cho cấu hình thắng"),
    code("""
for SEED in (0, 1):
    print('=' * 70, WINNER, 'seed', SEED)
    train_once(WINNER, DATA_BEST, seed=SEED, override=OVR.get(WINNER, ''))

d = pd.read_csv('results/experiments.csv').drop_duplicates(subset=['exp', 'seed'], keep='last')
w = d[d.exp == WINNER][['seed', 'precision', 'recall', 'map50', 'map50_95', 'map50_95_helmet', 'map50_95_nohelmet']]
display(w.round(4))
e0 = d[d.exp == 'e0']['map50_95']
print(f'{WINNER}: mAP50-95 = {w.map50_95.mean():.4f} ± {w.map50_95.std():.4f} (n={len(w)})')
print(f'E0    : mAP50-95 = {e0.mean():.4f} ± {e0.std():.4f} (n={len(e0)})')
print(f'Chênh lệch trung bình: {w.map50_95.mean() - e0.mean():+.4f}')
"""),
    md("""
### Bước 7 — Quét suy luận trên cả 3 seed, chọn theo trung bình valid v2c

Quy tắc (chốt trước khi chạy): lấy trung bình val mAP50-95 của 3 seed cho từng cấu hình (imgsz × TTA);
các cấu hình cách cao nhất < 0.005 coi là hòa → chọn cấu hình rẻ nhất (imgsz nhỏ nhất, ưu tiên không TTA).
Test chỉ dùng để báo cáo cấu hình đã chọn (mean ± std trên 3 seed).
"""),
    code("""
for SEED in (42, 0, 1):
    wts = f'weights/{WINNER}_s{SEED}.pt'
    tag = f'final_{WINNER}_s{SEED}'
    if os.path.exists(wts):
        sweep_once(tag, wts)

frames = []
for SEED in (42, 0, 1):
    f = f'docs/eval/final_{WINNER}_s{SEED}/sweep.csv'
    if os.path.exists(f):
        frames.append(pd.read_csv(f).assign(seed=SEED))
sw = pd.concat(frames)
agg = sw.groupby(['split', 'imgsz', 'tta'])['map50_95'].agg(['mean', 'std', 'count']).round(4).reset_index()
val = agg[agg.split == 'val']
top = val['mean'].max()
near = val[top - val['mean'] < 0.005].sort_values(['imgsz', 'tta'])
pick = near.iloc[0]
test = agg[(agg.split == 'test') & (agg.imgsz == pick.imgsz) & (agg.tta == pick.tta)].iloc[0]
default = agg[(agg.split == 'test') & (agg.imgsz == 800) & (agg.tta == 0)].iloc[0]
display(agg.pivot_table(index=['imgsz', 'tta'], columns='split', values=['mean', 'std']))
lines = [
    f'# Cấu hình suy luận cuối — {WINNER} ({int(pick["count"])} seed)', '',
    f'- Chọn theo trung bình val v2c: **imgsz {int(pick.imgsz)}, TTA {"có" if pick.tta else "không"}** (val {pick["mean"]:.4f}; cao nhất {top:.4f}; ngưỡng hòa 0.005).',
    f'- Test (75 ảnh) cấu hình đã chọn: **mAP50-95 {test["mean"]:.4f} ± {test["std"]:.4f}**.',
    f'- Test mặc định (800, không TTA): {default["mean"]:.4f} ± {default["std"]:.4f}.',
]
os.makedirs('docs/results', exist_ok=True)
open('docs/results/final_inference.md', 'w', encoding='utf-8').write('\\n'.join(lines) + '\\n')
agg.to_csv('docs/results/final_inference.csv', index=False)
backup()
display(Markdown('\\n'.join(lines)))
"""),
    md("### Bước 8 — Bảng tổng kết"),
    code("""
run('python -m src.modeling.report_tables')
backup()
display(Markdown(open('docs/results/summary_table.md', encoding='utf-8').read()))
"""),
    md("""
Sau khi chạy xong ngày 3: tải `MyDrive/LTTTNT/helmet_backup` về, đặt vào `archive/backups/` như các ngày trước.
"""),
    md("""
## 4D. MÁY PHỤ — chạy trên tài khoản Colab THỨ HAI, song song với 4C

Mục đích: train seed 0 và 1 (Bước 6 của 4C) cùng lúc với E11/E3b ở tài khoản chính, rút ngắn ngày 3 khoảng 50 phút.

**Ở tài khoản phụ:**
1. Upload cùng file `dist/helmet_colab.zip` vào `MyDrive/LTTTNT/helmet_colab.zip` của tài khoản phụ; bật GPU T4.
2. Chạy Phần 1, 2, 3, rồi **chỉ** các ô của phần 4D này (bỏ qua 4A, 4B, 4C).
3. Xong, tải `MyDrive/LTTTNT/seeds_e2.zip` (~70 MB) về máy, rồi upload vào `MyDrive/LTTTNT/` của **tài khoản chính**.
4. Ở tài khoản chính chạy Bước 5b, rồi Bước 6 (sẽ tự bỏ qua seed đã có), 7, 8.

Train trước cho **E2** vì nhiều khả năng E2 vẫn thắng (chạy thử E11 trên laptop được 0.568, thấp hơn E2 0.600).
Nếu Bước 5 ở tài khoản chính chọn cấu hình khác, `seeds_e2.zip` không được dùng cho E9 và Bước 6 tự train seed cho cấu hình thắng.
Seed ở máy phụ train cùng cấu hình, cùng GPU T4, nên gộp với seed 42 là hợp lệ.
"""),
    code(HELPER_CODE + """
SEED_EXP = 'e2'          # cấu hình cần thêm seed
SEED_DATA = 'configs/data_v2c_resolved.yaml'
for SEED in (0, 1):
    print('=' * 70, SEED_EXP, 'seed', SEED)
    train_once(SEED_EXP, SEED_DATA, seed=SEED)
"""),
    code("""
# Đóng gói kết quả seed để chuyển sang tài khoản chính
import csv, zipfile
out = f'{DRIVE_ROOT}/seeds_{SEED_EXP}.zip'
with open('results/experiments.csv', newline='', encoding='utf-8') as f:
    r = csv.DictReader(f); fields = r.fieldnames
    rows = [x for x in r if x['exp'] == SEED_EXP and x['seed'] in ('0', '1')]
with open('/content/seeds_rows.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('/content/seeds_rows.csv', 'seeds_rows.csv')
    for SEED in (0, 1):
        name = f'{SEED_EXP}_s{SEED}'
        for f in [f'weights/{name}.pt', f'results/{name}.json']:
            if os.path.exists(f):
                z.write(f, f)
        for dirpath, _, files in os.walk(f'runs/{name}'):
            for fn in files:
                z.write(os.path.join(dirpath, fn), os.path.join(dirpath, fn))
print(f'{len(rows)} dòng kết quả:', [(x["seed"], round(float(x["map50_95"]), 4)) for x in rows])
print('Đã tạo', out, f'({os.path.getsize(out) / 1e6:.1f} MB) — tải file này về rồi upload vào MyDrive/LTTTNT/ của tài khoản chính')
"""),

    md("""
## 4. Huấn luyện (ngày 2–3, trên `DATA_BEST`)

Mỗi dòng đổi **một biến** so với cấu hình thắng của bước trước. `DATA` mặc định là `DATA_BEST` đã chốt ở Phần 4A.

| Thứ tự | `EXP` | Thay đổi | Ghi chú | T4 |
|---|---|---|---|---|
| ngày 2 | `e2` | imgsz 800, batch 10 | vật thể nhỏ | ~50' |
| ngày 2 | `e3` | E2 + aug tuned (mosaic .8, mixup .1, scale .6, degrees 10, shear 2) | chống overfit | ~50' |
| ngày 2 | `e10_freeze` | + `freeze: 10` (đóng băng backbone) | nền E0 640; nếu E2 thắng thêm `--override imgsz=800 batch=10` | ~15–40' |
| ngày 3 | `e11_yolo11s` | YOLOv8s → YOLO11s | áp lên cấu hình thắng bằng `--override ...` | ~20–50' |
| ngày 3 | `e5` | YOLOv8m @ 800 (chỉ nếu còn GPU) | | ~70–90' |
| (đã xong) | `e0` | baseline v2a, 3 seed: mAP50-95 0.5707 ± 0.0064 | | |

Nếu báo **CUDA out of memory**, thêm `--override batch=4` (không đổi `imgsz`). Ghi đè nhiều tham số: `OVERRIDE = 'imgsz=800 batch=10'`.
"""),
    code("""
%cd {PROJECT}
EXP = 'e2'                              # <-- đổi ở đây
DATA = globals().get('DATA_BEST', 'configs/data_v2c_resolved.yaml')  # mặc định = DATA_BEST (Phần 4A)
OVERRIDE = ''                           # vd: 'imgsz=800 batch=10' khi áp E10/E11 lên cấu hình thắng
SEED = 42
import torch
DEVICE = '0' if torch.cuda.is_available() else 'cpu'
print('EXP =', EXP, '| DATA =', DATA, '| OVERRIDE =', OVERRIDE or '(không)')

OV = f'--override {OVERRIDE}' if OVERRIDE else ''
!python -m src.modeling.train --exp {EXP} --data {DATA} --seed {SEED} --device {DEVICE} {OV}
"""),
    md("### Backup kết quả (chạy ngay sau mỗi lần train)"),
    code(BACKUP_CODE),
    md("""
## 5. Phân tích lỗi (chạy sau khi đã có weights)

Sửa `TAG`, `WEIGHTS`, `IMGSZ` cho đúng thí nghiệm. `IMGSZ`: 640 cho e0/e1/e7, 800 cho e2/e3/e5, 960 cho e4.
Kết quả nằm trong `docs/eval/<TAG>/`: `report.md`, `conf_sweep.png`, `details.csv`, `images/` (FP đỏ, FN cam, TP xám).
"""),
    code("""
%cd {PROJECT}
TAG = 'e0'                         # <-- đổi ở đây
WEIGHTS = 'weights/e0_s42.pt'      # <-- đổi ở đây (vd: weights/e2_s42.pt)
IMGSZ = 640                        # <-- đổi ở đây
import torch
DEVICE = '0' if torch.cuda.is_available() else 'cpu'

!python -m src.modeling.analyze --weights {WEIGHTS} --tag {TAG} --data {PROJECT}/data/processed/helmet_dataset_v2a --imgsz {IMGSZ} --conf 0.25 --device {DEVICE}

from IPython.display import Markdown
Markdown(open(f'{PROJECT}/docs/eval/{TAG}/report.md', encoding='utf-8').read())
"""),
    md("### Backup sau khi phân tích"),
    code(BACKUP_CODE),
    md("""
## 5b. Quét cấu hình suy luận (E6 — imgsz lúc test và TTA, không train lại)

Thử các độ phân giải suy luận khác nhau và TTA (`augment=True`) trên **valid sạch v2c** để chọn,
sau đó xem kết quả trên test. Chỉ chọn theo cột `val` trong `sweep.md`.
Nên chạy cho weights của cấu hình tốt nhất (và có thể chạy cho E0 để thấy mức cải thiện thuần suy luận).
""" ),
    code("""
%cd {PROJECT}
TAG = 'e0_sweep'                    # <-- đổi ở đây (vd: e3_sweep)
WEIGHTS = 'weights/e0_s42.pt'       # <-- đổi ở đây
IMGSZ_LIST = '640 800 960'          # các độ phân giải muốn thử
import torch
DEVICE = '0' if torch.cuda.is_available() else 'cpu'

!python -m src.modeling.sweep_infer --weights {WEIGHTS} --data configs/data_v2a_resolved.yaml --val-data configs/data_v2c_resolved.yaml --tag {TAG} --imgsz {IMGSZ_LIST} --tta --device {DEVICE}
print(open(f'{PROJECT}/docs/eval/{TAG}/sweep.md', encoding='utf-8').read())
"""),
    md("### Backup sau khi quét suy luận"),
    code(BACKUP_CODE),
    md("## 6. Chạy thêm seed 0 và 1 cho cấu hình tốt nhất (E9)\n\nE0 đã đủ 3 seed (42, 0, 1). Mở dòng cấu hình thắng trong `EXPS` rồi chạy. Seed nào đã có weights sẽ **tự bỏ qua** (không chạy lại). Mặc định danh sách rỗng để tránh chạy nhầm."),
    code(HELPER_CODE + """
EXPS = [
    # (exp, data, override)
    # ('e2', 'configs/data_v2c_resolved.yaml', ''),                         # <-- mở dòng của cấu hình thắng
    # ('e10_freeze', 'configs/data_v2c_resolved.yaml', 'imgsz=800 batch=10'),
]
for EXP, DATA, OV in EXPS:
    for SEED in (0, 1):
        print('=' * 70, EXP, SEED)
        train_once(EXP, DATA, seed=SEED, override=OV)
if not EXPS:
    print('EXPS rỗng — chưa chạy gì.')
"""),
    md("### Backup sau khi chạy seed"),
    code(BACKUP_CODE),
    md("## 7. Tổng hợp bảng so sánh\n\nBảng chỉ gồm các thí nghiệm trên cùng tập test v2 (e0_v1 khác tập test nên được tách riêng)."),
    code("""
%cd {PROJECT}
!python -m src.modeling.report_tables
print(open(f'{PROJECT}/docs/results/summary_table.md', encoding='utf-8').read())
"""),
    md("""
## 8. Demo dự đoán trên dữ liệu mới

Cách dùng: tạo thư mục `LTTTNT/helmet_new_images` trên Google Drive và upload vài ảnh mới (giao thông, có/không mũ).
Nếu thư mục trống, notebook tạm demo trên ảnh test của v2a.
"""),
    code("""
%cd {PROJECT}
WEIGHTS = 'weights/e0_s42.pt'      # <-- đổi thành cấu hình tốt nhất
IMGSZ = 640                        # <-- đổi theo cấu hình tốt nhất
NEW_DIR = f'{DRIVE_ROOT}/helmet_new_images'

if os.path.isdir(NEW_DIR) and len(os.listdir(NEW_DIR)) > 0:
    SOURCE = NEW_DIR
else:
    SOURCE = f'{PROJECT}/data/processed/helmet_dataset_v2a/test/images'
    print('Chưa có ảnh mới trong', NEW_DIR, '-> demo tạm trên tập test v2a')

!python -m src.demo.predict --weights {WEIGHTS} --source {SOURCE} --out outputs/demo --conf 0.25 --imgsz {IMGSZ}

import glob
from IPython.display import Image, display
files = sorted(glob.glob(f'{PROJECT}/outputs/demo/runs/*.jpg'))[:6]
for f in files:
    display(Image(filename=f, width=420))

import pandas as pd
display(pd.read_csv(f'{PROJECT}/outputs/demo/counts.csv').head(10))
"""),
    md("## 9. Backup lần cuối và xem bảng kết quả"),
    code("""
import os, shutil
for name in ['runs', 'weights', 'results', 'docs', 'outputs']:
    src = os.path.join(PROJECT, name)
    if os.path.exists(src):
        shutil.copytree(src, os.path.join(BACKUP, name), dirs_exist_ok=True)
print('Đã backup vào', BACKUP)
print(open(f'{PROJECT}/results/experiments.csv', encoding='utf-8').read())
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    out = ROOT / "notebooks" / "Helmet_Colab.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[notebook] {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
