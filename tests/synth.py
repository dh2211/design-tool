"""Sinh design giả lập có đáp án (ground truth) để kiểm thử tách nền.

Vẽ ở độ phân giải gấp 4 rồi thu nhỏ để có mép khử răng cưa thật. Có thể thêm:
viền sticker trắng + nét xám mép ngoài, bóng đổ xám mờ, nhiễu, nén JPEG.
"""

from __future__ import annotations

import cv2
import numpy as np

SS = 4  # hệ số siêu lấy mẫu


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def render(
    size: int = 480,
    sticker: bool = False,
    border: int = 14,
    shadow: bool = True,
    noise: float = 1.0,
    jpeg: int | None = None,
    seed: int = 0,
    bg=(254, 254, 254),
):
    """Trả về (rgb uint8, gt_alpha float32 0..1, gt_rgb float32, info)."""
    rng = np.random.default_rng(seed)
    N = size * SS
    img = np.empty((N, N, 3), np.float32)
    img[:] = bg
    content = np.zeros((N, N), np.uint8)
    layers: list[tuple[np.ndarray, np.ndarray]] = []  # (mask uint8, màu HxWx3)

    def add(mask: np.ndarray, color) -> None:
        col = np.empty((N, N, 3), np.float32)
        col[:] = color
        layers.append((mask, col))
        content[mask > 0] = 1

    s = SS
    c = N // 2
    # 1) đĩa cam viền đen
    m = np.zeros((N, N), np.uint8)
    cv2.circle(m, (c - 60 * s, c - 40 * s), 70 * s, 1, -1)
    outline = cv2.dilate(m, _disk(3 * s)) - m
    add(m, (230, 120, 40))
    add(outline, (15, 15, 15))
    # 2) khối nhạt có vân (giống bọt sóng thêu), không viền, chạm mép ngoài nội dung
    m = np.zeros((N, N), np.uint8)
    cv2.ellipse(m, (c + 70 * s, c + 70 * s), (75 * s, 40 * s), 20, 0, 360, 1, -1)
    tex = np.empty((N, N, 3), np.float32)
    base = np.array([240, 228, 206], np.float32)
    grain = rng.normal(0, 1, (N // 8, N // 8)).astype(np.float32)
    grain = cv2.resize(grain, (N, N), interpolation=cv2.INTER_CUBIC)
    tex[:] = base
    tex += (grain * 16.0)[..., None] * np.array([1.0, 1.0, 1.2], np.float32)
    layers.append((m, np.clip(tex, 0, 255)))
    content[m > 0] = 1
    foam_mask = m.copy()
    # 3) hình gai nhọn (giống tóc/lá) tạo khe hẹp
    m = np.zeros((N, N), np.uint8)
    pts = []
    for i in range(16):
        ang = 2 * np.pi * i / 16
        r = (60 if i % 2 == 0 else 28) * s
        pts.append((int(c + 75 * s + r * np.cos(ang)), int(c - 110 * s + r * np.sin(ang))))
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    add(m, (60, 35, 20))
    # 4) bong bóng trắng có viền đen (nội dung trắng được bao kín)
    m = np.zeros((N, N), np.uint8)
    cv2.ellipse(m, (c - 70 * s, c + 95 * s), (55 * s, 35 * s), 0, 0, 360, 1, -1)
    ring = cv2.dilate(m, _disk(3 * s)) - m
    add(m, (255, 255, 255))
    add(ring, (10, 10, 10))
    # 5) khối xám nhạt mép sắc, không viền (dễ bị nhầm là bóng đổ)
    m = np.zeros((N, N), np.uint8)
    cv2.rectangle(m, (c + 20 * s, c + 150 * s), (c + 130 * s, c + 180 * s), 1, -1)
    add(m, (176, 176, 176))
    # 6) chữ đậm không có lòng kín (tránh lỗ nền bị bao)
    m = np.zeros((N, N), np.uint8)
    cv2.putText(m, "TLX", (c - 120 * s, c + 12 * s), cv2.FONT_HERSHEY_SIMPLEX, 2.2 * s, 1, 9 * s, cv2.LINE_AA)
    add(m, (30, 70, 160))

    gt_mask = content.copy()
    sk = None
    if sticker:
        sk = cv2.dilate(gt_mask, _disk(border * s))
        # đóng khe hẹp giống sticker thật
        sk = cv2.morphologyEx(sk, cv2.MORPH_CLOSE, _disk(border * s))
    if shadow:
        src = content if sk is None else sk
        sh = cv2.GaussianBlur(cv2.dilate(src, _disk(2 * s)).astype(np.float32), (0, 0), 3.0 * s)
        sh = np.roll(sh, (3 * s, 3 * s), axis=(0, 1))
        k = np.where(src > 0, 0.0, sh * 0.30)
        img *= (1.0 - k)[..., None]
    if sk is not None:
        line = cv2.dilate(sk, _disk(2 * s)) - sk
        img[sk > 0] = (255, 255, 255)
        img[line > 0] = (210, 210, 210)
    for mask, col in layers:
        img[mask > 0] = col[mask > 0]

    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    gt_alpha = cv2.resize(gt_mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    # màu thật của nội dung (không lẫn nền) để so khử màu nền
    num = np.zeros((N, N, 3), np.float32)
    for mask, col in layers:
        num[mask > 0] = col[mask > 0]
    gt_rgb = cv2.resize(num * gt_mask[..., None], (size, size), interpolation=cv2.INTER_AREA)
    gt_rgb = gt_rgb / np.maximum(gt_alpha, 1e-6)[..., None]
    foam = cv2.resize(foam_mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)

    if noise > 0:
        small = small + rng.normal(0, noise, small.shape).astype(np.float32)
    rgb = np.clip(np.round(small), 0, 255).astype(np.uint8)
    if jpeg:
        ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()
    sk_small = None
    if sk is not None:
        sk_small = cv2.resize(sk.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    info = {"border": border if sticker else 0, "foam": foam, "sticker_mask": sk_small}
    return rgb, gt_alpha.astype(np.float32), gt_rgb.astype(np.float32), info


def to_rgba(rgb: np.ndarray) -> np.ndarray:
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
