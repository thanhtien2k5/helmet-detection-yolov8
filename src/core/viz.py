"""Ve box va tao contact sheet de kiem tra nhan bang mat."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .geom import xywhn_to_xyxy

COLORS = {0: (0, 200, 0), 1: (220, 30, 30)}
CLASS_NAMES = {0: "helmet", 1: "no helmet"}
FONT = None


def _font(size: int = 14):
    global FONT
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_boxes(
    img: Image.Image,
    boxes: list[tuple[int, float, float, float, float]],
    width: int = 3,
    show_labels: bool = True,
) -> Image.Image:
    """Ve box len anh. boxes: list (cls, cx, cy, w, h) chuan hoa."""
    img = img.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    font = _font(max(12, int(min(W, H) / 40)))
    for cls, cx, cy, w, h in boxes:
        x1, y1, x2, y2 = xywhn_to_xyxy(cx, cy, w, h)
        color = COLORS.get(cls, (255, 200, 0))
        draw.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=color, width=width)
        if show_labels:
            text = CLASS_NAMES.get(cls, str(cls))
            tx, ty = x1 * W + 2, max(0, y1 * H - font.size - 3)
            bbox = draw.textbbox((tx, ty), text, font=font)
            draw.rectangle(bbox, fill=color)
            draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
    return img


def make_grid(images: list[Image.Image], cols: int = 4, cell: int = 360, pad: int = 6) -> Image.Image:
    if not images:
        raise ValueError("empty image list")
    rows = (len(images) + cols - 1) // cols
    W = cols * cell + (cols + 1) * pad
    H = rows * cell + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (24, 24, 24))
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        im = im.copy()
        im.thumbnail((cell, cell))
        x = pad + c * (cell + pad) + (cell - im.width) // 2
        y = pad + r * (cell + pad) + (cell - im.height) // 2
        canvas.paste(im, (x, y))
    return canvas


def save_grid(images: list[Image.Image], path: str | Path, cols: int = 4, cell: int = 360) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_grid(images, cols=cols, cell=cell).save(path, quality=90)


def crop_box(
    img: Image.Image,
    cx: float,
    cy: float,
    w: float,
    h: float,
    margin: float = 0.35,
    out: int = 200,
) -> Image.Image:
    """Cat vung quanh box (co mo rong) va dua ve anh vuong kich thuoc out."""
    W, H = img.size
    x1, y1, x2, y2 = xywhn_to_xyxy(cx, cy, w, h)
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0.0, x1 - bw * margin)
    y1 = max(0.0, y1 - bh * margin)
    x2 = min(1.0, x2 + bw * margin)
    y2 = min(1.0, y2 + bh * margin)
    crop = img.crop((int(x1 * W), int(y1 * H), max(int(x2 * W), int(x1 * W) + 2), max(int(y2 * H), int(y1 * H) + 2)))
    side = max(crop.size)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square.resize((out, out), Image.BILINEAR)


def tile_crops(
    items: list[tuple[Image.Image, int, str]],
    cols: int = 10,
    cell: int = 150,
    pad: int = 4,
) -> Image.Image:
    """items: (crop, cls, caption). Tra ve contact sheet co vien mau theo lop."""
    if not items:
        raise ValueError("empty items")
    rows = (len(items) + cols - 1) // cols
    W = cols * cell + (cols + 1) * pad
    H = rows * cell + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (20, 20, 20))
    font = _font(12)
    for i, (crop, cls, caption) in enumerate(items):
        r, c = divmod(i, cols)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + pad)
        canvas.paste(crop.resize((cell, cell)), (x, y))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=COLORS.get(cls, (255, 255, 0)), width=3)
        draw.text((x + 4, y + cell - 15), caption[:24], fill=(255, 255, 255), font=font)
    return canvas
