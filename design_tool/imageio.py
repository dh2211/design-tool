"""Đọc/ghi ảnh (hỗ trợ đường dẫn tiếng Việt trên Windows, ghi DPI vào PNG)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUPPORTED = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def read_rgba(path: str | Path) -> np.ndarray:
    """Đọc ảnh bất kỳ -> uint8 HxWx4 (RGB + alpha)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I"):
            arr = np.asarray(im, np.float32)
            arr = (arr / max(arr.max(), 1.0) * 255.0).astype(np.uint8)
            im = Image.fromarray(arr, "L")
        im = im.convert("RGBA")
        return np.array(im)


def write_png(path: str | Path, rgba: np.ndarray, dpi: int = 300) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(path, format="PNG", dpi=(dpi, dpi), optimize=False, compress_level=6)


def preview(rgba: np.ndarray, max_side: int = 700) -> np.ndarray:
    """Ảnh xem nhanh: design đặt trên nền đen | đỏ | trắng | ô caro."""
    h, w = rgba.shape[:2]
    s = min(1.0, max_side / max(h, w))
    im = Image.fromarray(rgba, "RGBA")
    if s < 1.0:
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    W, H = im.size
    tiles = []
    for bg in ((20, 20, 20), (190, 30, 45), (255, 255, 255), None):
        if bg is None:
            yy, xx = np.mgrid[0:H, 0:W]
            chk = (((yy // 12) + (xx // 12)) % 2).astype(np.uint8)
            base_arr = np.where(chk[..., None] == 1, 200, 255).astype(np.uint8).repeat(3, axis=2)
            base = Image.fromarray(base_arr, "RGB").convert("RGBA")
        else:
            base = Image.new("RGBA", (W, H), bg + (255,))
        base.alpha_composite(im)
        tiles.append(base.convert("RGB"))
    sheet = Image.new("RGB", (W * 4 + 30, H), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * (W + 10), 0))
    return np.array(sheet)
