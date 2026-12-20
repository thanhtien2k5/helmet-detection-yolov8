"""HelmetVision — trang web demo so sanh mo hinh nhan dien mu bao hiem (Gradio).

Chay CUNG LUC hai mo hinh tren cung mot anh / khung webcam de so sanh truc tiep:
  - Base (E0): YOLOv8s mac dinh, du lieu v2a, imgsz 640, khong TTA      -> weights/e0_s42.pt
  - Cai tien (E2): du lieu v2c, train imgsz 800, suy luan 800 + TTA     -> weights/e2_s42.pt

Cai dat va chay (tu thu muc goc du an):
    pip install gradio
    python app.py                 # mo http://127.0.0.1:7861
    python app.py --share         # tren Colab: tao link cong khai tam thoi
Bo cuc trang web mot trang: thanh dieu huong, hero (anh ket qua that cua E2), hang chi so, khu demo (anh / webcam),
quy trinh cai tien, bang ket qua + bieu do tu docs/report/figures, chan trang. Cam hung bo cuc: Horizon UI (MIT).
"""
from __future__ import annotations

import argparse
import html
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = {0: "helmet", 1: "no helmet"}
COLORS = {0: (5, 180, 120), 1: (238, 60, 60)}  # RGB: xanh = doi mu, do = khong doi mu
PRESETS = {
    "Cân bằng (0.25, khuyến nghị)": 0.25,
    "Cảnh báo: ít bỏ sót người không đội mũ (0.06)": 0.06,
    "Chắc chắn: ít báo nhầm (0.40)": 0.40,
}
# so lieu tren tap test v2 (75 anh / 88 box), TB 3 seed — docs/results/final_inference.md, bootstrap.md, speed.md
MODELS = {
    "base": {"name": "Base — E0", "desc": "YOLOv8s mặc định · data v2a · 640", "weights": "e0_s42.pt",
             "imgsz": 640, "tta": False, "map": "0.570"},
    "improved": {"name": "Cải tiến — E2", "weights": "e2_s42.pt", "imgsz": 800, "tta": True, "map": "0.604"},
}

_models: dict = {}
# Gradio goi tu nhieu luong; torch/CUDA tren Python 3.15 sap neu mo hinh dung tu luong khac luong da tao no
# -> moi lan tao mo hinh va du doan deu chay trong MOT luong rieng co dinh.
_infer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
DEVICE = None
HALF = False  # fp16 tren GPU (dat trong _warmup)
_last = {"t": 0.0, "fps": 0.0}  # do FPS thuc te cua tab webcam


def _get_model(path: str):
    if path not in _models:
        from ultralytics import YOLO
        _models[path] = YOLO(path)
    return _models[path]


def _clean(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = np.stack([image] * 3, -1)
    return np.ascontiguousarray(image[:, :, :3])  # webcam co the tra RGBA


def draw(img: np.ndarray, boxes, labels, confs) -> np.ndarray:
    import cv2
    out = img.copy()
    t = max(2, round(min(out.shape[:2]) / 300))
    fs = 0.5 * t / 2
    for (x1, y1, x2, y2), c, p in zip(boxes.astype(int), labels, confs):
        col = COLORS[int(c)]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, t)
        txt = f"{NAMES[int(c)]} {p:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(out, txt, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, t // 2))
    return out


def detect(image: np.ndarray, key: str, conf: float, tta: bool | None = None, fast: bool = False) -> tuple[np.ndarray, dict]:
    """Chay mot mo hinh tren anh RGB. Tra ve (anh ve khung, thong ke)."""
    m = MODELS[key]
    tta = m["tta"] if tta is None else tta
    bgr = np.ascontiguousarray(image[:, :, ::-1])  # Gradio dua RGB; Ultralytics nhan BGR

    def _run():  # moi thao tac voi torch (ke ca doc ket qua) deu nam trong luong suy luan
        t0 = time.perf_counter()
        r = _get_model(str(ROOT / "weights" / m["weights"])).predict(
            bgr, imgsz=m["imgsz"], conf=conf, iou=0.5, augment=tta, device=DEVICE, quantize=16 if (HALF and fast) else None,
            verbose=False)[0]
        b = r.boxes
        if len(b):
            out = b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
        else:
            out = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
        return (*out, (time.perf_counter() - t0) * 1000)

    xyxy, cls, cf, ms = _infer.submit(_run).result()
    st = {"ok": int((cls == 0).sum()), "bad": int((cls == 1).sum()), "ms": ms,
          "conf_mean": float(cf.mean()) if len(cf) else 0.0, "n": len(cls)}
    return draw(image, xyxy, cls, cf), st


# ---------- HTML (phong cach Horizon UI) ----------

# =====================================================================================================
# GIAO DIEN — trang web mot trang: thanh dieu huong, hero, khu demo, cach hoat dong, ket qua, chan trang
# =====================================================================================================
ICON = {
    "helmet": '<svg viewBox="0 0 24 24"><path d="M12 3C7 3 3 7 3 12v2h18v-2c0-5-4-9-9-9zm-1 2.07V9h2V5.07A7 7 0 0118.93 12H5.07A7 7 0 0111 5.07zM2 16v2h20v-2H2z"/></svg>',
    "chart": '<svg viewBox="0 0 24 24"><path d="M5 9.2h3V19H5zM10.6 5h2.8v14h-2.8zm5.6 8H19v6h-2.8z"/></svg>',
    "up": '<svg viewBox="0 0 24 24"><path d="M16 6l2.29 2.29-4.88 4.88-4-4L2 16.59 3.41 18l6-6 4 4 6.3-6.29L22 12V6z"/></svg>',
    "bolt": '<svg viewBox="0 0 24 24"><path d="M7 2v11h3v9l7-12h-4l4-8z"/></svg>',
    "shield": '<svg viewBox="0 0 24 24"><path d="M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16l-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z"/></svg>',
    "ok": '<svg viewBox="0 0 24 24"><path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/></svg>',
    "warn": '<svg viewBox="0 0 24 24"><path d="M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z"/></svg>',
    "clock": '<svg viewBox="0 0 24 24"><path d="M12 2a10 10 0 100 20 10 10 0 000-20zm1 11h-5v-2h3V6h2v7z"/></svg>',
    "data": '<svg viewBox="0 0 24 24"><path d="M12 3C7.58 3 4 4.79 4 7v10c0 2.21 3.59 4 8 4s8-1.79 8-4V7c0-2.21-3.58-4-8-4zm0 2c3.87 0 6 1.5 6 2s-2.13 2-6 2-6-1.5-6-2 2.13-2 6-2zm6 12c0 .5-2.13 2-6 2s-6-1.5-6-2v-2.23c1.61.78 3.72 1.23 6 1.23s4.39-.45 6-1.23V17zm0-4.55c-1.3.95-3.58 1.55-6 1.55s-4.7-.6-6-1.55V9.64c1.47.83 3.61 1.36 6 1.36s4.53-.53 6-1.36v2.81z"/></svg>',
    "cpu": '<svg viewBox="0 0 24 24"><path d="M15 9H9v6h6V9zm-2 4h-2v-2h2v2zm8-2V9h-2V7a2 2 0 00-2-2h-2V3h-2v2h-2V3H9v2H7a2 2 0 00-2 2v2H3v2h2v2H3v2h2v2a2 2 0 002 2h2v2h2v-2h2v2h2v-2h2a2 2 0 002-2v-2h2v-2h-2v-2h2zm-4 6H7V7h10v10z"/></svg>',
    "eye": '<svg viewBox="0 0 24 24"><path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17a5 5 0 110-10 5 5 0 010 10zm0-8a3 3 0 100 6 3 3 0 000-6z"/></svg>',
    "check2": '<svg viewBox="0 0 24 24"><path d="M19 3H5a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2V5a2 2 0 00-2-2zm-9 14l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/></svg>',
    "arrow": '<svg viewBox="0 0 24 24"><path d="M12 4l-1.41 1.41L16.17 11H4v2h12.17l-5.58 5.59L12 20l8-8z"/></svg>',
    "cam": '<svg viewBox="0 0 24 24"><path d="M17 10.5V7a1 1 0 00-1-1H4a1 1 0 00-1 1v10a1 1 0 001 1h12a1 1 0 001-1v-3.5l4 4v-11l-4 4z"/></svg>',
}


def _b64(path: Path, max_w: int = 1400) -> str:
    """Nhung anh vao HTML (base64) de khong phu thuoc duong dan file cua Gradio."""
    import base64
    import cv2
    if not path.exists():
        return ""
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im.shape[1] > max_w:
        im = cv2.resize(im, (max_w, round(im.shape[0] * max_w / im.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _b64_rgb(img: np.ndarray) -> str:
    import base64
    import cv2
    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def model_head(key: str, tta: bool | None = None) -> str:
    m = MODELS[key]
    tta = m["tta"] if tta is None else tta
    if key == "base":
        return ('<div class="mh"><div class="mh-l"><span class="pill pill-gray">Base</span><b>E0 · YOLOv8s gốc</b></div>'
                '<span class="mh-r">640 px · mAP 0.570</span></div>')
    return ('<div class="mh"><div class="mh-l"><span class="pill pill-brand">Cải tiến</span><b>E2 · YOLOv8s v2c</b></div>'
            f'<span class="mh-r">800 px{" + TTA" if tta else ""} · mAP 0.604</span></div>')


def stats_html(st: dict | None) -> str:
    if st is None:
        return ('<div class="st st-empty"><div><i>—</i><span>Đội mũ</span></div><div><i>—</i><span>Không đội mũ</span></div>'
                '<div><i>—</i><span>Thời gian</span></div></div>')
    bad = "st-bad" if st["bad"] else ""
    return (f'<div class="st"><div class="st-ok"><i>{st["ok"]}</i><span>Đội mũ</span></div>'
            f'<div class="{bad}"><i>{st["bad"]}</i><span>Không đội mũ</span></div>'
            f'<div><i>{st["ms"]:.0f}<small> ms</small></i><span>Thời gian</span></div></div>')


EMPTY_TABLE = ('<div class="hv-card verdict verdict-empty">' + ICON["eye"] +
               '<div><b>Chưa có kết quả</b><p>Tải ảnh lên hoặc chọn một ảnh mẫu, sau đó bấm <b>So sánh hai mô hình</b>.</p></div></div>')


def verdict_html(s0: dict, s1: dict) -> str:
    rows = [("Đội mũ", s0["ok"], s1["ok"]), ("Không đội mũ", s0["bad"], s1["bad"]),
            ("Tổng số người phát hiện", s0["n"], s1["n"]),
            ("Độ tin cậy trung bình", f'{s0["conf_mean"]:.2f}', f'{s1["conf_mean"]:.2f}'),
            ("Thời gian xử lý", f'{s0["ms"]:.0f} ms', f'{s1["ms"]:.0f} ms')]
    body = "".join(f"<tr><td>{html.escape(a)}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
    d = s1["n"] - s0["n"]
    if s1["bad"] or s0["bad"]:
        tone, icon = "warn", ICON["warn"]
        head = f'Phát hiện người không đội mũ — Base: {s0["bad"]}, Cải tiến: {s1["bad"]}'
    else:
        tone, icon = "ok", ICON["shield"]
        head = "Không phát hiện người vi phạm"
    if d > 0:
        sub = f"Mô hình cải tiến tìm thêm <b>{d}</b> người so với base."
    elif d < 0:
        sub = f"Mô hình cải tiến tìm ít hơn <b>{-d}</b> người (base báo nhầm hoặc cải tiến bỏ sót — xem ảnh)."
    else:
        sub = "Hai mô hình tìm được số người bằng nhau."
    return (f'<div class="hv-card verdict"><div class="vd-head vd-{tone}">{icon}<div><b>{head}</b><p>{sub}</p></div></div>'
            f'<table class="tbl"><thead><tr><th>Chỉ số</th><th>Base · E0</th><th>Cải tiến · E2</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def compare(image, preset, conf_custom, use_custom, tta):
    if image is None:
        e = stats_html(None)
        return None, e, None, e, EMPTY_TABLE
    image = _clean(image)
    conf = conf_custom if use_custom else PRESETS.get(preset, 0.25)
    i0, s0 = detect(image, "base", conf)
    i1, s1 = detect(image, "improved", conf, tta)
    return i0, stats_html(s0), i1, stats_html(s1), verdict_html(s0, s1)


def compare_stream(frame, preset, tta):
    """Webcam: thu nho khung (canh dai 640), fp16, TTA mac dinh tat -> nhanh hon nhieu so voi tab anh."""
    import cv2
    if frame is None:
        return None, None, ""
    frame = _clean(frame)
    h, w = frame.shape[:2]
    k = 640 / max(h, w)
    if k < 1:
        frame = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    conf = PRESETS.get(preset, 0.25)
    i0, s0 = detect(frame, "base", conf, fast=True)
    i1, s1 = detect(frame, "improved", conf, tta, fast=True)
    now = time.perf_counter()
    if _last["t"]:
        inst = 1.0 / max(now - _last["t"], 1e-3)
        _last["fps"] = inst if _last["fps"] == 0 or inst < 1 else 0.8 * _last["fps"] + 0.2 * inst
    _last["t"] = now
    line = (f'<div class="live"><span class="live-dot"></span><b>{_last["fps"]:.1f} FPS</b>'
            f'<span class="sep"></span><span class="pill pill-gray">Base</span> đội {s0["ok"]} · '
            f'<b class="red">không đội {s0["bad"]}</b> · {s0["ms"]:.0f} ms'
            f'<span class="sep"></span><span class="pill pill-brand">Cải tiến{" + TTA" if tta else ""}</span> '
            f'đội {s1["ok"]} · <b class="red">không đội {s1["bad"]}</b> · {s1["ms"]:.0f} ms</div>')
    return i0, i1, line


# ---------- cac khoi HTML tinh ----------
def navbar_html(gpu_name: str) -> str:
    return f'''
<nav class="nav"><div class="hv-wrap nav-in">
  <a class="logo" href="#top"><span class="logo-mark">{ICON["helmet"]}</span>Helmet<b>Vision</b></a>
  <div class="nav-links"><a href="#demo">Demo</a><a href="#how">Cách hoạt động</a><a href="#results">Kết quả</a><a href="#about">Dự án</a></div>
  <div class="nav-status"><span class="dot"></span>Mô hình sẵn sàng · {html.escape(gpu_name)}</div>
</div></nav>'''


def hero_html(hero_src: str) -> str:
    img = f'<img src="{hero_src}" alt="Ảnh minh họa kết quả nhận diện">' if hero_src else ""
    return f'''
<section class="hero" id="top"><div class="hero-bg"></div><div class="hv-wrap hero-in">
  <div class="hero-text">
    <span class="eyebrow"><span class="dot"></span>Đồ án Lập trình Trí tuệ Nhân tạo · YOLOv8s</span>
    <h1>Phát hiện người <span class="grad">không đội mũ bảo hiểm</span> theo thời gian thực</h1>
    <p class="lead">Mô hình được cải tiến qua 16 lần huấn luyện có kiểm soát: làm sạch dữ liệu, tăng độ phân giải và suy luận
      đa tỉ lệ. So sánh trực tiếp với mô hình gốc ngay trên ảnh hoặc webcam của bạn.</p>
    <div class="cta"><a class="btn btn-main" href="#demo">Dùng thử ngay {ICON["arrow"]}</a>
      <a class="btn btn-ghost" href="#results">Xem kết quả kiểm định</a></div>
    <div class="trust"><span>{ICON["check2"]}Test 75 ảnh · 88 người</span><span>{ICON["check2"]}Trung bình 3 seed</span>
      <span>{ICON["check2"]}Bootstrap KTC 95%</span></div>
  </div>
  <div class="hero-visual">
    <div class="window"><div class="win-bar"><i></i><i></i><i></i><span>e2_s42.pt · 800 px + TTA</span></div>{img}</div>
    <div class="float f1"><span class="fi fi-red">{ICON["warn"]}</span><div><b>3 người</b><small>không đội mũ</small></div></div>
    <div class="float f2"><span class="fi fi-green">{ICON["up"]}</span><div><b>+0.034</b><small>mAP50-95 so với gốc (không TTA)</small></div></div>
  </div>
</div></section>'''


def kpi_html() -> str:
    items = [("chart", "0.570", "mAP50-95 mô hình gốc", "E0 · 640 px"),
             ("up", "0.604", "mAP50-95 mô hình cải tiến", "E2 · 800 px + TTA"),
             ("shield", "+0.004", "Khi mô hình gốc cũng dùng TTA", "KTC 95% [−0.016, +0.025]: chưa có ý nghĩa"),
             ("bolt", "44 FPS", "So sánh 2 mô hình trực tiếp", "RTX 3060 Laptop · fp16")]
    cards = "".join(f'<div class="kpi"><span class="kpi-i">{ICON[i]}</span><div><b>{v}</b><p>{t}</p><small>{s}</small></div></div>'
                    for i, v, t, s in items)
    return f'<div class="hv-wrap kpis">{cards}</div>'


def section_head(eyebrow: str, title: str, sub: str, sid: str = "") -> str:
    idattr = f' id="{sid}"' if sid else ""
    return f'<div class="sec-head"{idattr}><span class="sec-eyebrow">{eyebrow}</span><h2>{title}</h2><p>{sub}</p></div>'


def how_html() -> str:
    steps = [("data", "Làm sạch dữ liệu", "Phát hiện 287/800 ảnh ngoài miền giao thông, 7 nhóm ảnh trùng, sửa nhãn sai; tách bộ valid sạch (v2c)."),
             ("cpu", "Huấn luyện có kiểm soát", "Mỗi thí nghiệm chỉ đổi một yếu tố; giữ cái thắng ≥ 0.01 mAP. Cấu hình E2: ảnh 800 px, dữ liệu v2c."),
             ("eye", "Suy luận đa tỉ lệ", "Chọn imgsz 800 + TTA trên tập valid (không nhìn test) — tăng độ nhạy với người bị che, ở xa."),
             ("shield", "Kiểm định thống kê", "3 seed, bootstrap cặp 2000 lần trên 75 ảnh test; thử 9 kiểu ảnh xấu, đo tốc độ GPU/CPU.")]
    cards = "".join(f'<div class="step"><div class="step-top"><span class="step-i">{ICON[i]}</span><span class="step-n">0{k + 1}</span></div>'
                    f'<h3>{t}</h3><p>{d}</p></div>' for k, (i, t, d) in enumerate(steps))
    return ('<section class="sec sec-alt"><div class="hv-wrap">'
            + section_head("Quy trình", "Từ dữ liệu thô đến mô hình đáng tin cậy",
                           "Bốn bước cải tiến, mỗi bước đều có số liệu kiểm chứng trong báo cáo.", "how")
            + f'<div class="steps">{cards}</div></div></section>')


def results_html(fig_ladder: str, fig_rob: str) -> str:
    rows = [("E0", "Baseline YOLOv8s, dữ liệu v2a, 640", "0.570", "base"),
            ("E7", "Bỏ ảnh chân dung khỏi train", "−0.064", "neg"),
            ("E10", "Đóng băng backbone", "−0.044", "neg"),
            ("E3", "Tăng cường dữ liệu mạnh", "−0.019", "neg"),
            ("E2", "Dữ liệu v2c + train 800 px", "0.586", "pos"),
            ("E11", "Đổi sang YOLO11s (so với E2)", "−0.019", "neg"),
            ("E2 + TTA", "Suy luận 800 px + TTA (cấu hình cuối)", "0.604", "win")]
    body = "".join(f'<tr class="r-{c}"><td><b>{e}</b></td><td>{d}</td><td>{v}</td></tr>' for e, d, v, c in rows)
    figs = ""
    if fig_ladder:
        figs += f'<figure class="hv-card fig"><img src="{fig_ladder}" alt="Chuỗi thí nghiệm"><figcaption>Chuỗi thí nghiệm — mAP50-95 trên tập test.</figcaption></figure>'
    if fig_rob:
        figs += f'<figure class="hv-card fig"><img src="{fig_rob}" alt="Độ bền"><figcaption>Độ bền khi ảnh xấu (mờ, tối, nhiễu, sương mù…) ở 3 mức.</figcaption></figure>'
    return ('<section class="sec"><div class="hv-wrap">'
            + section_head("Kết quả", "Cải tiến được kiểm chứng, kể cả những gì không hiệu quả",
                           "Thí nghiệm thất bại được giữ lại như kết quả âm — không chọn lọc số đẹp.", "results")
            + f'<div class="res-grid"><div class="hv-card res-table"><table class="tbl tbl-res"><thead><tr><th>Mã</th><th>Thay đổi</th>'
              f'<th>mAP50-95 / Δ</th></tr></thead><tbody>{body}</tbody></table>'
              '<p class="note">Tập test v2 (75 ảnh / 88 người). Δ: chênh lệch so với cấu hình tốt nhất tại thời điểm thử. Chi tiết: báo cáo mục 7.</p></div>'
            + f'<div class="figs">{figs}</div></div></div></section>')


def footer_html() -> str:
    return f'''
<footer class="foot" id="about"><div class="hv-wrap foot-in">
  <div><a class="logo logo-w" href="#top"><span class="logo-mark">{ICON["helmet"]}</span>Helmet<b>Vision</b></a>
    <p>Đồ án môn Lập trình Trí tuệ Nhân tạo — nhận diện người đội / không đội mũ bảo hiểm bằng YOLOv8s.</p></div>
  <div><h4>Tài liệu</h4><p>docs/report/BAO_CAO_TIEU_LUAN.pdf</p><p>docs/results/deployment_eval.md</p><p>docs/IMPROVEMENT_PLAN.md</p></div>
  <div><h4>Chạy demo</h4><p>python app.py</p><p>python -m src.demo.realtime --compare</p><p>python -m src.demo.predict --source anh.jpg</p></div>
  <div><h4>Giới hạn đã biết</h4><p>Người ở rất xa (khung nhỏ)</p><p>Ảnh mờ do chuyển động mạnh</p><p>Bộ test nhỏ: KTC ±0.10 / mô hình</p></div>
</div><div class="hv-wrap foot-bottom">Giao diện lấy cảm hứng bố cục từ Horizon UI (giấy phép MIT). Số liệu: results/experiments.csv.</div></footer>'''


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');
:root{--brand:#4F46E5;--brand2:#7C3AED;--brand-l:#EEF0FF;--ink:#0F172A;--ink2:#334155;--mute:#64748B;--line:#E2E8F0;
 --bg:#F8FAFC;--green:#10B981;--red:#EF4444;--amber:#F59E0B;--navy:#0B1023;
 --sh-sm:0 1px 2px rgba(15,23,42,.06),0 1px 3px rgba(15,23,42,.08);--sh:0 10px 30px -12px rgba(15,23,42,.18),0 4px 10px -6px rgba(15,23,42,.08);
 --sh-lg:0 30px 60px -20px rgba(30,27,75,.45)}
html{scroll-behavior:smooth}
body,gradio-app,.gradio-container{background:var(--bg)!important;font-family:'Be Vietnam Pro',system-ui,sans-serif!important;color:var(--ink)}
.gradio-container{max-width:none!important;padding:0!important;margin:0!important}
.gradio-container>.main,.gradio-container .contain,.app{padding:0!important;max-width:none!important}
footer:not(.foot),div.show-api{display:none!important}
.html-container{padding:0!important}
.hv-wrap{max-width:1240px;margin:0 auto;padding:0 28px;box-sizing:border-box}
a{text-decoration:none}
svg{flex:0 0 auto}
/* NAV */
.nav{position:sticky;top:0;z-index:50;background:rgba(11,16,35,.82);backdrop-filter:saturate(180%) blur(14px);border-bottom:1px solid rgba(255,255,255,.08)}
.nav-in{display:flex;align-items:center;justify-content:space-between;height:66px}
.logo{display:flex;align-items:center;gap:10px;color:#fff;font-weight:600;font-size:20px;letter-spacing:-.4px}
.logo b{font-weight:800;background:linear-gradient(90deg,#A5B4FC,#C4B5FD);-webkit-background-clip:text;background-clip:text;color:transparent}
.logo-mark{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,var(--brand),var(--brand2));display:grid;place-items:center;box-shadow:0 6px 16px -4px rgba(99,102,241,.7)}
.logo-mark svg{width:20px;height:20px;fill:#fff}
.nav-links{display:flex;gap:30px}.nav-links a{color:#CBD5E1;font-size:14.5px;font-weight:500;transition:.2s}.nav-links a:hover{color:#fff}
.nav-status{display:flex;align-items:center;gap:8px;color:#E2E8F0;font-size:13px;padding:7px 14px;border-radius:999px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12)}
.dot{width:8px;height:8px;border-radius:50%;background:#34D399;box-shadow:0 0 0 4px rgba(52,211,153,.2);display:inline-block}
@media(max-width:900px){.nav-links{display:none}}
/* HERO */
.hero{position:relative;overflow:hidden;background:var(--navy);padding:76px 0 150px}
.hero-bg{position:absolute;inset:0;background:
  radial-gradient(800px 400px at 85% 10%,rgba(124,58,237,.45),transparent 60%),
  radial-gradient(700px 500px at 10% 90%,rgba(79,70,229,.40),transparent 60%),
  linear-gradient(rgba(255,255,255,.04) 1px,transparent 1px) 0 0/44px 44px,
  linear-gradient(90deg,rgba(255,255,255,.04) 1px,transparent 1px) 0 0/44px 44px}
.hero-in{position:relative;display:grid;grid-template-columns:1.05fr 1fr;gap:56px;align-items:center}
@media(max-width:1000px){.hero-in{grid-template-columns:1fr}}
.eyebrow{display:inline-flex;align-items:center;gap:10px;color:#C7D2FE;font-size:13px;font-weight:500;padding:7px 14px;border-radius:999px;background:rgba(99,102,241,.16);border:1px solid rgba(165,180,252,.25)}
.hero h1{color:#fff;font-size:48px;line-height:1.1;font-weight:800;letter-spacing:-1.6px;margin:22px 0 18px}
.grad{background:linear-gradient(90deg,#A5B4FC 0%,#F0ABFC 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{color:#94A3B8;font-size:17px;line-height:1.7;margin:0 0 30px;max-width:560px}
.cta{display:flex;gap:14px;flex-wrap:wrap}
.btn{display:inline-flex;align-items:center;gap:8px;height:50px;padding:0 24px;border-radius:12px;font-weight:600;font-size:15px;transition:.2s}
.btn svg{width:18px;height:18px;fill:currentColor}
.btn-main{background:linear-gradient(135deg,var(--brand),var(--brand2));color:#fff!important;box-shadow:0 12px 28px -10px rgba(99,102,241,.9)}
.btn-main:hover{transform:translateY(-2px);box-shadow:0 18px 34px -12px rgba(99,102,241,1)}
.btn-ghost{color:#E2E8F0!important;border:1px solid rgba(255,255,255,.2);background:rgba(255,255,255,.04)}.btn-ghost:hover{background:rgba(255,255,255,.1)}
.trust{display:flex;gap:22px;flex-wrap:wrap;margin-top:30px}
.trust span{display:flex;align-items:center;gap:7px;color:#94A3B8;font-size:13.5px}.trust svg{width:17px;height:17px;fill:#34D399}
.hero-visual{position:relative}
.window{border-radius:18px;overflow:hidden;background:#111827;border:1px solid rgba(255,255,255,.12);box-shadow:var(--sh-lg);transform:perspective(1400px) rotateY(-6deg) rotateX(2deg)}
.win-bar{display:flex;align-items:center;gap:7px;padding:11px 14px;background:#1F2937;border-bottom:1px solid rgba(255,255,255,.06)}
.win-bar i{width:11px;height:11px;border-radius:50%;background:#EF4444}.win-bar i:nth-child(2){background:#F59E0B}.win-bar i:nth-child(3){background:#10B981}
.win-bar span{margin-left:10px;color:#9CA3AF;font-size:12px;font-family:ui-monospace,monospace}
.window img{display:block;width:100%}
.float{position:absolute;display:flex;align-items:center;gap:12px;background:#fff;border-radius:14px;padding:12px 16px;box-shadow:var(--sh-lg)}
.float b{display:block;font-size:18px;color:var(--ink);line-height:1.1}.float small{color:var(--mute);font-size:12px}
.fi{width:38px;height:38px;border-radius:10px;display:grid;place-items:center}.fi svg{width:20px;height:20px}
.fi-red{background:#FEE2E2}.fi-red svg{fill:var(--red)}.fi-green{background:#D1FAE5}.fi-green svg{fill:var(--green)}
.f1{left:-28px;bottom:36px}.f2{right:-14px;top:-22px}
/* KPI */
.kpis{position:relative;z-index:5;margin-top:-92px;display:grid;grid-template-columns:repeat(4,1fr);gap:18px}
@media(max-width:1000px){.kpis{grid-template-columns:repeat(2,1fr)}}
.kpi{display:flex;gap:14px;align-items:flex-start;background:#fff;border-radius:18px;padding:22px;box-shadow:var(--sh);border:1px solid var(--line)}
.kpi-i{width:44px;height:44px;border-radius:12px;background:var(--brand-l);display:grid;place-items:center}.kpi-i svg{width:22px;height:22px;fill:var(--brand)}
.kpi b{font-size:26px;font-weight:800;letter-spacing:-.8px;color:var(--ink)}.kpi p{margin:2px 0 2px;color:var(--ink2);font-size:14px;font-weight:500}
.kpi small{color:var(--mute);font-size:12.5px}
/* SECTIONS */
.sec{padding:88px 0}.sec-alt{background:#fff;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.sec-head{text-align:center;max-width:720px;margin:0 auto 44px;scroll-margin-top:90px}
.sec-eyebrow{color:var(--brand);font-weight:700;font-size:13px;letter-spacing:1.6px;text-transform:uppercase}
.sec-head h2{font-size:38px;font-weight:800;letter-spacing:-1.2px;margin:10px 0 12px;color:var(--ink);line-height:1.2}
.sec-head p{color:var(--mute);font-size:16.5px;margin:0;line-height:1.6}
/* DEMO area (gradio blocks) */
.hv-demo{padding:84px 0 70px!important;max-width:1240px!important;margin:0 auto!important;box-sizing:border-box;padding-left:28px!important;padding-right:28px!important;gap:18px!important}
.hv-toolbar{background:#fff!important;border:1px solid var(--line)!important;border-radius:16px!important;box-shadow:var(--sh-sm)!important;padding:14px 18px!important;align-items:center!important;gap:18px!important}
.hv-toolbar .block,.hv-toolbar fieldset,.hv-toolbar .form,.hv-toolbar>div{border:none!important;box-shadow:none!important;background:transparent!important;padding:0!important}
.hv-card,.hv-panel{background:#fff!important;border:1px solid var(--line)!important;border-radius:18px!important;box-shadow:var(--sh-sm)!important}
.hv-panel{padding:18px!important;gap:14px!important}
.hv-panel .block{border-radius:12px!important}
.panel-title{font-size:16px;font-weight:700;color:var(--ink);margin:0;display:flex;align-items:center;gap:8px}
.panel-title svg{width:20px;height:20px;fill:var(--brand)}
.panel-sub{color:var(--mute);font-size:13px;margin:4px 0 0}
.mh{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.mh-l{display:flex;align-items:center;gap:10px}.mh-l b{font-size:15.5px;color:var(--ink)}
.mh-r{color:var(--mute);font-size:13px;font-weight:500}
.pill{display:inline-flex;align-items:center;height:24px;padding:0 10px;border-radius:999px;font-size:12px;font-weight:700;letter-spacing:.2px}
.pill-gray{background:#F1F5F9;color:#475569}.pill-brand{background:var(--brand-l);color:var(--brand)}
.st{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.st>div{border:1px solid var(--line);border-radius:12px;padding:10px 12px;background:#FBFCFE}
.st i{display:block;font-style:normal;font-size:22px;font-weight:800;color:var(--ink);letter-spacing:-.5px}
.st i small{font-size:12px;color:var(--mute);font-weight:600}
.st span{font-size:12.5px;color:var(--mute);font-weight:500}
.st .st-ok i{color:var(--green)}.st .st-bad{background:#FEF2F2;border-color:#FECACA}.st .st-bad i{color:var(--red)}
.st-empty i{color:#CBD5E1!important}
.verdict{padding:22px!important}
.verdict-empty{display:flex;gap:16px;align-items:center;color:var(--mute)}
.verdict-empty>svg{width:40px;height:40px;fill:#C7D2FE}.verdict-empty b{color:var(--ink)}.verdict-empty p{margin:4px 0 0}
.vd-head{display:flex;gap:14px;align-items:flex-start;padding:14px 16px;border-radius:14px;margin-bottom:14px}
.vd-head svg{width:26px;height:26px;margin-top:2px}.vd-head b{font-size:15.5px}.vd-head p{margin:3px 0 0;color:var(--ink2);font-size:14px}
.vd-warn{background:#FFF7ED;border:1px solid #FED7AA}.vd-warn svg{fill:var(--amber)}
.vd-ok{background:#ECFDF5;border:1px solid #A7F3D0}.vd-ok svg{fill:var(--green)}
table.tbl{width:100%;border-collapse:separate!important;border-spacing:0;font-size:14px;border:none!important}
.tbl th,.tbl td{border:none!important;background:none!important}
.tbl th{color:var(--mute);font-weight:600;text-align:left;padding:10px 12px!important;border-bottom:1px solid var(--line)!important;font-size:12.5px;text-transform:uppercase;letter-spacing:.6px}
.tbl td{padding:12px!important;border-bottom:1px solid #F1F5F9!important;color:var(--ink);font-weight:600}
.tbl td:first-child{color:var(--ink2);font-weight:500}
.tbl tr:last-child td{border-bottom:none!important}
.live{display:flex;flex-wrap:wrap;align-items:center;gap:8px;background:#fff;border:1px solid var(--line);border-radius:14px;padding:12px 16px;box-shadow:var(--sh-sm);font-size:14px}
.live-dot{width:9px;height:9px;border-radius:50%;background:var(--red);animation:pulse 1.4s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(239,68,68,.5)}100%{box-shadow:0 0 0 10px rgba(239,68,68,0)}}
.sep{width:1px;height:18px;background:var(--line);margin:0 8px}.red{color:var(--red)}
/* gradio controls */
button.primary{background:linear-gradient(135deg,var(--brand),var(--brand2))!important;border:none!important;color:#fff!important;border-radius:12px!important;font-weight:700!important;height:48px;box-shadow:0 10px 22px -10px rgba(99,102,241,.9)!important;font-family:inherit!important}
button.primary:hover{filter:brightness(1.08)}
.tabs>.tab-wrapper,[role=tablist]{border:none!important}
[role=tablist]{background:#EEF2F7!important;border-radius:12px!important;padding:5px!important;display:inline-flex!important;gap:4px;width:max-content}
[role=tab]{border:none!important;border-radius:9px!important;font-weight:600!important;color:var(--mute)!important;padding:8px 16px!important;font-family:inherit!important}
[role=tab][aria-selected=true]{background:#fff!important;color:var(--ink)!important;box-shadow:var(--sh-sm)}
[role=tab][aria-selected=true]::after{display:none!important}
input[type=radio]:checked,input[type=checkbox]:checked{background-color:var(--brand)!important;border-color:var(--brand)!important}
input[type=range]{accent-color:var(--brand)}
.hv-toolbar label.selected,.hv-toolbar [data-testid*=radio] label:has(input:checked){border-color:var(--brand)!important;background:var(--brand-l)!important;color:var(--brand)!important}
/* STEPS */
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:20px}
@media(max-width:1000px){.steps{grid-template-columns:repeat(2,1fr)}}
.step{border:1px solid var(--line);border-radius:18px;padding:24px;background:linear-gradient(180deg,#fff,#FAFBFF);transition:.25s}
.step:hover{transform:translateY(-4px);box-shadow:var(--sh);border-color:#C7D2FE}
.step-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:18px}
.step-i{width:46px;height:46px;border-radius:12px;background:linear-gradient(135deg,var(--brand),var(--brand2));display:grid;place-items:center}
.step-i svg{width:22px;height:22px;fill:#fff}.step-n{font-size:30px;font-weight:800;color:#E0E7FF}
.step h3{font-size:17px;margin:0 0 8px;color:var(--ink)}.step p{margin:0;color:var(--mute);font-size:14px;line-height:1.6}
/* RESULTS */
.res-grid{display:grid;grid-template-columns:1fr 1.25fr;gap:22px;align-items:start}
@media(max-width:1000px){.res-grid{grid-template-columns:1fr}}
.res-table{padding:10px 8px 16px!important}
.tbl-res tr.r-neg td:last-child{color:var(--red)}.tbl-res tr.r-pos td:last-child{color:var(--green)}
.tbl-res tr.r-win td{background:var(--brand-l)!important;color:var(--brand)!important;font-weight:800}
.tbl-res tr.r-win td:first-child{border-radius:10px 0 0 10px}.tbl-res tr.r-win td:last-child{border-radius:0 10px 10px 0}
.note{color:var(--mute);font-size:12.5px;margin:12px 12px 0}
.figs{display:grid;gap:18px}.fig{margin:0;padding:12px!important;overflow:hidden}
.fig img{width:100%;display:block;border-radius:10px}.fig figcaption{color:var(--mute);font-size:13px;padding:10px 4px 2px}
/* FOOTER */
.foot{background:var(--navy);color:#94A3B8;padding:64px 0 0;scroll-margin-top:70px}
.foot-in{display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;gap:36px}
@media(max-width:900px){.foot-in{grid-template-columns:1fr 1fr}}
.foot h4{color:#fff!important;font-size:14px;margin:4px 0 14px}.foot p{margin:0 0 8px;font-size:13.5px;line-height:1.6;color:#94A3B8!important}
.foot-in>div:not(:first-child) p{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;color:#A5B4FC!important}
.logo-w{margin-bottom:14px}
.foot-bottom{color:#64748B!important;border-top:1px solid rgba(255,255,255,.08);margin-top:44px;padding:20px 28px;font-size:12.5px;color:#64748B}
.hv-panel{flex-grow:1}
.hv-toolbar .form{border:none!important;gap:18px!important}
.hv-toolbar span[data-testid=block-info],.hv-toolbar .block-info{font-weight:600;color:var(--ink2)}
.hv-toolbar label{border-radius:10px!important}
.hv-panel .image-container,.hv-panel [data-testid=image]{border-radius:12px;overflow:hidden;background:#F8FAFC}
"""


def main() -> None:
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    DEVICE = args.device or None

    import gradio as gr

    examples_dir = ROOT / "data" / "samples"
    ex_files = sorted(examples_dir.glob("*.jpg"))[:8] if examples_dir.exists() else []
    examples = [[str(p)] for p in ex_files] or None

    def _warmup():  # nap ca 2 mo hinh + chay thu (ca fp32 va fp16) de lan bam dau khong cham
        global HALF
        import torch
        HALF = torch.cuda.is_available() and DEVICE != "cpu"
        dummy = np.zeros((480, 640, 3), np.uint8)
        for m in MODELS.values():
            for tta in {m["tta"], False}:
                for half in {False, HALF}:
                    _get_model(str(ROOT / "weights" / m["weights"])).predict(
                        dummy, imgsz=m["imgsz"], augment=tta, device=DEVICE, quantize=16 if half else None, verbose=False)
        return torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "") if HALF else "CPU"
    gpu_name = _infer.submit(_warmup).result()
    print("[app] da nap 2 mo hinh:", ", ".join(m["weights"] for m in MODELS.values()), "|", gpu_name)

    hero_src = ""
    if ex_files:
        import cv2
        # chay truoc ca 8 anh mau qua 2 mo hinh -> lan bam dau khi demo khong bi cham do khoi tao theo kich thuoc anh
        for f in ex_files:
            im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
            detect(im, "base", 0.25)
            detect(im, "improved", 0.25)
        # anh hero: ket qua that cua mo hinh cai tien tren anh test dau tien
        im = cv2.imdecode(np.fromfile(str(ex_files[0]), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        hero_src = _b64_rgb(detect(im, "improved", 0.25)[0])
    figs = ROOT / "docs" / "report" / "figures"
    fig_ladder, fig_rob = _b64(figs / "fig_ladder.png"), _b64(figs / "fig_robustness.png")

    theme = gr.themes.Base(font=[gr.themes.GoogleFont("Be Vietnam Pro"), "system-ui", "sans-serif"],
                           primary_hue="indigo", radius_size="lg")

    with gr.Blocks(title="HelmetVision · Nhận diện mũ bảo hiểm", fill_width=True) as demo:
        gr.HTML(navbar_html(gpu_name) + hero_html(hero_src) + kpi_html())

        with gr.Column(elem_classes="hv-demo"):
            gr.HTML(section_head("Dùng thử", "So sánh trực tiếp hai mô hình",
                                 "Mỗi ảnh hoặc khung webcam được chạy đồng thời qua mô hình gốc và mô hình cải tiến.", "demo"))
            with gr.Row(elem_classes="hv-toolbar", equal_height=True):
                preset = gr.Radio(list(PRESETS), value=list(PRESETS)[0], label="Ngưỡng tin cậy", scale=3)
                tta = gr.Checkbox(True, label="TTA cho mô hình cải tiến (ảnh)", scale=1)
                with gr.Column(scale=1, min_width=200):
                    use_custom = gr.Checkbox(False, label="Dùng ngưỡng tùy chỉnh")
                    conf = gr.Slider(0.01, 0.9, value=0.25, step=0.01, label="conf", show_label=False)
            with gr.Tabs():
                with gr.Tab("Ảnh"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=4, elem_classes="hv-panel"):
                            gr.HTML(f'<p class="panel-title">{ICON["eye"]}Ảnh đầu vào</p>'
                                    '<p class="panel-sub">Kéo thả ảnh, dán từ clipboard hoặc chọn ảnh mẫu bên dưới.</p>')
                            inp = gr.Image(type="numpy", show_label=False, height=300)
                            btn = gr.Button("So sánh hai mô hình", variant="primary")
                            if examples:
                                gr.Examples(examples, inputs=[inp], label="Ảnh mẫu từ tập test", examples_per_page=8)
                        with gr.Column(scale=5, elem_classes="hv-panel"):
                            gr.HTML(model_head("base"))
                            out0 = gr.Image(show_label=False, height=330, interactive=False)
                            st0 = gr.HTML(stats_html(None))
                        with gr.Column(scale=5, elem_classes="hv-panel"):
                            head1 = gr.HTML(model_head("improved"))
                            out1 = gr.Image(show_label=False, height=330, interactive=False)
                            st1 = gr.HTML(stats_html(None))
                    table = gr.HTML(EMPTY_TABLE)
                    btn.click(compare, [inp, preset, conf, use_custom, tta], [out0, st0, out1, st1, table])

                with gr.Tab("Webcam thời gian thực"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=4, elem_classes="hv-panel"):
                            gr.HTML(f'<p class="panel-title">{ICON["cam"]}Webcam</p><p class="panel-sub">Bấm biểu tượng '
                                    'camera và cho phép trình duyệt truy cập. Khung được thu về 640 px, chạy fp16.</p>')
                            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", show_label=False, height=300)
                            cam_tta = gr.Checkbox(False, label="TTA cho mô hình cải tiến (chậm gấp đôi)")
                        with gr.Column(scale=5, elem_classes="hv-panel"):
                            gr.HTML(model_head("base"))
                            cam0 = gr.Image(show_label=False, height=330, interactive=False)
                        with gr.Column(scale=5, elem_classes="hv-panel"):
                            cam_head1 = gr.HTML(model_head("improved", False))
                            cam1 = gr.Image(show_label=False, height=330, interactive=False)
                    live = gr.HTML('<div class="live"><span class="live-dot"></span>Chưa bật webcam</div>')
                    cam.stream(compare_stream, [cam, preset, cam_tta], [cam0, cam1, live],
                               stream_every=0.04, concurrency_limit=1, show_progress="hidden")
            tta.change(lambda v: model_head("improved", v), tta, head1)
            cam_tta.change(lambda v: model_head("improved", v), cam_tta, cam_head1)

        gr.HTML(how_html() + results_html(fig_ladder, fig_rob) + footer_html())

    def launch_port(start_port: int):
        for port in range(start_port, start_port + 20):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                if sock.connect_ex(("127.0.0.1", port)) != 0:
                    try:
                        demo.launch(share=args.share, server_port=port, theme=theme, css=CSS)
                        return
                    except OSError as exc:
                        print(f"[app] cổng {port} không thể dùng: {exc}")
        raise SystemExit("Không tìm được cổng trống trong khoảng 7861-7880.")

    launch_port(args.port)


if __name__ == "__main__":
    main()
