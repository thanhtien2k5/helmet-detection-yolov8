"""Demo thoi gian thuc: nhan dien mu bao hiem tu webcam, video hoac luong camera IP (RTSP/HTTP).

Hien cua so co khung (xanh: doi mu, do: khong doi mu), FPS, so nguoi va canh bao.
Tuy chon --track: gan ID cho tung nguoi (ByteTrack) va lay lop theo da so tren --vote khung gan nhat
cua nguoi do -> giam canh bao nhap nhay giua cac khung.

Chay (tu thu muc goc du an):
    python -m src.demo.realtime                          # webcam mac dinh (so 0)
    python -m src.demo.realtime --source 1               # webcam thu hai
    python -m src.demo.realtime --source video.mp4 --save outputs/realtime.mp4
    python -m src.demo.realtime --source rtsp://...      # camera IP
    python -m src.demo.realtime --track                  # theo vet + bo phieu nhieu khung
    python -m src.demo.realtime --compare                # so sanh truc tiep: base E0 (trai) | cai tien E2 (phai)
Phim: q / Esc = thoat, t = bat/tat TTA, space = tam dung, s = luu anh khung hien tai.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = {0: "helmet", 1: "no helmet"}
COLORS = {0: (60, 180, 75), 1: (40, 40, 220)}  # BGR


def parse_source(s: str):
    return int(s) if s.isdigit() else s


def draw(frame, boxes, clss, confs, ids, alert_ids, fps, tta, n_ok, n_bad, paused):
    t = max(2, round(min(frame.shape[:2]) / 360))
    for i, ((x1, y1, x2, y2), c, p) in enumerate(zip(boxes.astype(int), clss, confs)):
        col = COLORS[int(c)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, t)
        label = f"{NAMES[int(c)]} {p:.2f}"
        if ids is not None:
            label = f"#{int(ids[i])} " + label
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(frame, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    # thanh trang thai
    h, w = frame.shape[:2]
    bar = (0, 0, 180) if n_bad else (40, 40, 40)
    cv2.rectangle(frame, (0, 0), (w, 34), bar, -1)
    msg = f"FPS {fps:4.1f} | TTA {'on' if tta else 'off'} | doi mu {n_ok} | KHONG doi mu {n_bad}"
    if n_bad:
        msg += "  <-- CANH BAO"
    if paused:
        msg += "  [TAM DUNG]"
    cv2.putText(frame, msg, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


def label_bar(frame, text):
    """Nhan ten mo hinh o goc duoi trai (dung khi --compare)."""
    h = frame.shape[0]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(frame, (0, h - th - 18), (tw + 20, h), (251, 42, 66), -1)  # BGR cua #422AFB
    cv2.putText(frame, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="so webcam (0, 1...), duong dan video, hoac URL rtsp/http")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "e2_s42.pt"))
    ap.add_argument("--imgsz", type=int, default=None, help="mac dinh 800 neu co GPU, 640 neu chi CPU")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                    help="mac dinh bat neu co GPU (~32 FPS tren RTX 3060 Laptop), tat neu chi CPU")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="")
    ap.add_argument("--track", action="store_true", help="theo vet ByteTrack + bo phieu nhieu khung")
    ap.add_argument("--vote", type=int, default=5, help="so khung gan nhat dung de bo phieu lop khi --track")
    ap.add_argument("--save", default="", help="luu video ket qua (.mp4)")
    ap.add_argument("--no-show", action="store_true", help="khong mo cua so (chay nen / do toc do)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--compare", action="store_true", help="chay them mo hinh base E0 (640, khong TTA), ghep canh nhau")
    ap.add_argument("--base-weights", default=str(ROOT / "weights" / "e0_s42.pt"))
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="fp16 tren GPU (nhanh hon)")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    gpu = torch.cuda.is_available() and args.device != "cpu"
    imgsz = args.imgsz or (800 if gpu else 640)
    tta = gpu if args.tta is None else args.tta
    device = args.device or (0 if gpu else "cpu")
    model = YOLO(args.weights)
    base = YOLO(args.base_weights) if args.compare else None
    q = 16 if (gpu and args.fp16) else None
    if args.compare and args.tta is None:
        tta = False  # chay 2 mo hinh moi khung -> mac dinh tat TTA de giu FPS cao (bat lai bang phim t)
    dummy = np.zeros((480, 640, 3), np.uint8)
    for _ in range(3):  # khoi dong GPU de FPS hien thi dung ngay tu dau
        model.predict(dummy, imgsz=imgsz, augment=tta, device=device, quantize=q, verbose=False)
        if base is not None:
            base.predict(dummy, imgsz=640, device=device, quantize=q, verbose=False)

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Khong mo duoc nguon '{args.source}'. Webcam: thu --source 1; video: kiem tra duong dan.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    print(f"[realtime] nguon {args.source} | {Path(args.weights).name} | imgsz {imgsz} | TTA {tta} | "
          f"thiet bi {'GPU' if gpu else 'CPU'} | track {args.track}")

    history = defaultdict(lambda: deque(maxlen=args.vote))  # id -> lop cac khung gan nhat
    times = deque(maxlen=30)
    paused, frame, n = False, None, 0
    stats = {"frames": 0, "bad_frames": 0}
    win = "Nhan dien mu bao hiem (q: thoat)"
    while True:
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            kw = dict(imgsz=imgsz, conf=args.conf, iou=0.5, augment=tta, device=device, quantize=q, verbose=False)
            r = (model.track(frame, persist=True, tracker="bytetrack.yaml", **kw) if args.track else model.predict(frame, **kw))[0]
            b = r.boxes
            boxes = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
            clss = b.cls.cpu().numpy().astype(int) if len(b) else np.zeros(0, int)
            confs = b.conf.cpu().numpy() if len(b) else np.zeros(0)
            ids = b.id.cpu().numpy().astype(int) if (args.track and b.id is not None) else None
            if ids is not None:
                # bo phieu theo da so tren --vote khung gan nhat cua cung mot nguoi -> nhan on dinh, it nhap nhay
                for i, c in zip(ids, clss):
                    history[int(i)].append(int(c))
                clss = np.array([1 if sum(history[int(i)]) * 2 > len(history[int(i)]) else 0 for i in ids], int)
            if base is not None:
                rb = base.predict(frame, imgsz=640, conf=args.conf, iou=0.5, device=device, quantize=q, verbose=False)[0].boxes
                b_boxes = rb.xyxy.cpu().numpy() if len(rb) else np.zeros((0, 4))
                b_clss = rb.cls.cpu().numpy().astype(int) if len(rb) else np.zeros(0, int)
                b_confs = rb.conf.cpu().numpy() if len(rb) else np.zeros(0)
            times.append(time.perf_counter() - t0)
            n += 1
        fps = len(times) / max(sum(times), 1e-6)
        n_ok, n_bad = int((clss == 0).sum()), int((clss == 1).sum())
        stats["frames"] += 0 if paused else 1
        stats["bad_frames"] += 0 if paused else int(n_bad > 0)
        vis = draw(frame.copy(), boxes, clss, confs, ids, None, fps, tta, n_ok, n_bad, paused)
        if base is not None:
            vb = draw(frame.copy(), b_boxes, b_clss, b_confs, None, None, fps, False,
                      int((b_clss == 0).sum()), int((b_clss == 1).sum()), paused)
            label_bar(vb, "BASE E0 (640)")
            label_bar(vis, f"CAI TIEN E2 ({imgsz}{' + TTA' if tta else ''})")
            vis = np.hstack([vb, np.full((vis.shape[0], 6, 3), 255, np.uint8), vis])
            if vis.shape[1] > 1920:  # cua so qua rong -> thu nho cho vua man hinh
                k = 1920 / vis.shape[1]
                vis = cv2.resize(vis, (1920, round(vis.shape[0] * k)), interpolation=cv2.INTER_AREA)
        if args.save:
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (vis.shape[1], vis.shape[0]))
            if not paused:
                writer.write(vis)
        if not args.no_show:
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("t"):
                tta = not tta
                times.clear()
            if k == ord(" "):
                paused = not paused
            if k == ord("s"):
                out = ROOT / "outputs" / f"realtime_{int(time.time())}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".jpg", vis)[1].tofile(str(out))
                print("[realtime] da luu", out)
        if args.max_frames and n >= args.max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
        print("[realtime] video ->", args.save)
    cv2.destroyAllWindows()
    print(f"[realtime] {stats['frames']} khung, FPS mo hinh trung binh ~{fps:.1f}, "
          f"{stats['bad_frames']} khung co nguoi khong doi mu")


if __name__ == "__main__":
    main()
