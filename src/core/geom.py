"""Cac ham hinh hoc cho box dinh dang YOLO (chuan hoa)."""
from __future__ import annotations


def xywhn_to_xyxy(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    """Chuyen (cx, cy, w, h) chuan hoa sang (x1, y1, x2, y2) chuan hoa."""
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def area_xyxy(box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = area_xyxy(a) + area_xyxy(b) - inter
    return inter / union if union > 0 else 0.0


def iou_xywhn(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return iou_xyxy(xywhn_to_xyxy(*a), xywhn_to_xyxy(*b))


def size_bucket(area: float) -> str:
    """Phan loai theo ti le dien tich box / dien tich anh."""
    if area < 0.01:
        return "small"
    if area < 0.10:
        return "medium"
    return "large"


def touches_border(x: float, y: float, w: float, h: float, margin: float = 0.02) -> bool:
    return (
        x - w / 2 <= margin
        or y - h / 2 <= margin
        or x + w / 2 >= 1 - margin
        or y + h / 2 >= 1 - margin
    )
