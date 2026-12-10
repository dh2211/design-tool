"""Tách nền design POD / sticker và làm sạch mép.

Bài toán: design do AI vẽ thường nằm trên nền trắng (hoặc một màu), có thể kèm
viền sticker trắng và bóng đổ xám. Cần ra file PNG trong suốt:
  * không dính pixel nền ở mép (không quầng trắng/xám khi in lên áo tối),
  * giữ đủ nội dung, kể cả phần màu nhạt nằm trong design,
  * với sticker: giữ viền trắng, viền đều và mép mịn, bỏ bóng xám bên ngoài.

Các bước (giải thích chi tiết trong docs/thuat-toan-tach-nen.md):
  1. estimate_background  đọc dải mép ảnh -> màu nền, độ đồng màu, mức nhiễu.
  2. segment_plain        loang từ mép ảnh qua pixel giống nền -> nền R; loang
                          tiếp qua "bóng đổ" = pixel xám nhạt VÀ mịn -> R2.
                          Khối xám phẳng có mép sắc (nội dung xám thật), khối
                          nhạt có vân, nét mảnh không bị loang vào.
  3. find_sticker         tìm nét cắt xám mờ chạy song song nội dung mà phía
                          trong là dải trắng -> là sticker, độ dày viền = khoảng
                          cách tới nét cắt. Bỏ dải trắng + nét cắt + bóng ngoài.
  4. refine_edges         chỉ xét dải vài px quanh mép. Mỗi pixel mép được coi
                          là hỗn hợp (màu nội dung F, màu nền B): chọn F lân cận
                          giải thích pixel tốt nhất, alpha = tỉ lệ hỗn hợp, rồi
                          khử màu nền khỏi pixel. Pixel mờ cách lõi cứng > 1 px
                          (bóng đổ, quầng) bị xóa.
  5. build_sticker        vẽ lại miếng giấy = nội dung nới đều w px rồi đóng
                          các khe lõm hẹp, mép khử răng cưa; nội dung đặt lên.

Định danh kỹ thuật giữ tiếng Anh; chú thích tiếng Việt.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi

# ---------------------------------------------------------------------------
# Tham số
# ---------------------------------------------------------------------------


@dataclass
class Options:
    """Tùy chọn xử lý. Giá trị None = tự tính theo ảnh."""

    mode: str = "auto"  # auto | sticker | cutout
    bg_tol: Optional[float] = None  # ngưỡng "giống nền" (0-255, theo kênh lệch nhiều nhất)
    light_tol: float = 110.0  # pixel trắng/xám nhạt: lệch nền <= ngưỡng này ...
    neutral_tol: Optional[float] = None  # ... và không màu (xám thuần); None = theo nhiễu
    soft_tol: Optional[float] = None  # độ "mịn" tối đa của bóng đổ (|Laplacian|); None = theo nhiễu
    border_px: Optional[float] = None  # độ dày viền sticker; None = tự đo; 0 = không viền
    border_color: tuple = (255, 255, 255)
    holes: str = "keep"  # keep | remove | ai : xử lý vùng nền bị bao kín (lòng chữ O...)
    ai: str = "auto"  # auto | on | off
    edge_band: int = 2  # độ sâu (px) dải mép được tính lại alpha
    min_island_px: Optional[int] = None  # mảnh vụn nhỏ hơn bị bỏ
    pad: Optional[int] = None  # nới khung ảnh (px); None = tự (sticker: viền + 3)
    max_border_frac: float = 0.08  # viền dày tối đa = 8% cạnh ngắn của ảnh


@dataclass
class Background:
    color: np.ndarray  # float32 (3,) RGB
    share: float  # tỉ lệ pixel dải mép giống màu nền
    noise: float  # mức nhiễu nền (0-255)
    transparent: bool  # ảnh vào đã có nền trong suốt

    @property
    def plain(self) -> bool:
        return self.share >= 0.5

    @property
    def light(self) -> bool:
        return float(self.color.mean()) >= 180.0


@dataclass
class Result:
    rgba: np.ndarray  # uint8 HxWx4 (RGB + alpha)
    report: dict = field(default_factory=dict)
    debug: dict = field(default_factory=dict)  # các mask trung gian (bool / float)


# ---------------------------------------------------------------------------
# Tiện ích mask
# ---------------------------------------------------------------------------

_CROSS = ndi.generate_binary_structure(2, 1)  # 4-liên thông
_SQUARE = ndi.generate_binary_structure(2, 2)  # 8-liên thông


def touching_border(mask: np.ndarray) -> np.ndarray:
    """Các thành phần 4-liên thông của mask có chạm mép ảnh.

    Dùng 4-liên thông để vùng nền không "lọt" qua khe chéo 1 px của nét viền.
    """
    lab, n = ndi.label(mask, structure=_CROSS)
    if n == 0:
        return np.zeros(mask.shape, bool)
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    keep = np.zeros(n + 1, bool)
    keep[np.unique(edge[edge > 0])] = True
    return keep[lab]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Lấp mọi lỗ kín (phần không thuộc mask và không thông ra mép ảnh)."""
    return ~touching_border(~mask)


def remove_islands(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Bỏ các mảnh 8-liên thông nhỏ hơn min_px pixel."""
    if min_px <= 1:
        return mask
    lab, n = ndi.label(mask, structure=_SQUARE)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def dist_to(mask: np.ndarray) -> np.ndarray:
    """Khoảng cách Euclid (float32) từ mỗi pixel tới pixel gần nhất thuộc mask."""
    src = np.where(mask, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def depth_in(mask: np.ndarray) -> np.ndarray:
    """Với pixel thuộc mask: khoảng cách tới pixel gần nhất ngoài mask."""
    src = np.where(mask, 255, 0).astype(np.uint8)
    return cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


# ---------------------------------------------------------------------------
# 1. Ước lượng nền
# ---------------------------------------------------------------------------


def estimate_background(rgb: np.ndarray, alpha: Optional[np.ndarray] = None) -> Background:
    h, w = rgb.shape[:2]
    b = max(2, int(round(min(h, w) * 0.01)))
    ring = np.zeros((h, w), bool)
    ring[:b] = True
    ring[-b:] = True
    ring[:, :b] = True
    ring[:, -b:] = True

    transparent = False
    if alpha is not None:
        transparent = float((alpha[ring] < 128).mean()) >= 0.5

    px = rgb[ring].astype(np.float32)
    if alpha is not None:
        opaque = alpha[ring] >= 128
        if opaque.sum() >= 16:
            px = px[opaque]
    color = np.median(px, axis=0).astype(np.float32)
    dist = np.abs(px - color).max(axis=1)
    close = dist <= 16
    share = float(close.mean()) if len(dist) else 0.0
    noise = float(np.percentile(dist[close], 95)) if close.any() else 16.0
    return Background(color=color, share=share, noise=noise, transparent=transparent)


def auto_bg_tol(bg: Background) -> float:
    """Ngưỡng giống nền: nền sạch -> 12, nền nhiễu (JPEG, nén) -> cao hơn."""
    return float(np.clip(2.0 * bg.noise + 10.0, 12.0, 40.0))


def color_distance(rgb: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Độ lệch màu theo kênh lệch nhiều nhất (0-255), int16."""
    c = np.round(np.asarray(color, np.float32)).astype(np.int16)
    return np.abs(rgb.astype(np.int16) - c).max(axis=2)


def smooth_chroma(rgb: np.ndarray, k: int = 5) -> np.ndarray:
    """Lọc trung vị riêng kênh màu (giữ nguyên độ sáng): bỏ nhiễu màu / khối màu
    của ảnh nén JPEG trước khi xét "xám thuần" (bóng đổ). Mép màu vẫn giữ."""
    ycc = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2YCrCb)
    ycc[..., 1] = cv2.medianBlur(ycc[..., 1], k)
    ycc[..., 2] = cv2.medianBlur(ycc[..., 2], k)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def neutral_offset(rgb: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Độ lệch của pixel khỏi "trục" màu nền (đường từ đen tới màu nền).

    Bóng đổ = màu nền bị làm tối -> nằm sát trục (giá trị nhỏ).
    Nền trắng: đây chính là độ lệch khỏi trục xám.
    """
    I = rgb.astype(np.float32)
    u = np.asarray(color, np.float32)
    norm = float(np.linalg.norm(u))
    if norm < 1e-3:  # nền đen: không có trục, coi như không xét
        return np.full(rgb.shape[:2], 1e3, np.float32)
    u = u / norm
    proj = (I @ u)[..., None] * u
    return np.linalg.norm(I - proj, axis=2)


# ---------------------------------------------------------------------------
# 2. Phân vùng trên nền đồng màu
# ---------------------------------------------------------------------------


@dataclass
class Segmentation:
    d: np.ndarray  # độ lệch màu so với nền (int16)
    tol: float
    R: np.ndarray  # nền ngoài: loang từ mép ảnh qua pixel giống nền
    R2: np.ndarray  # R + bóng đổ mờ (+ viền trắng và nét cắt nếu là sticker)
    K: np.ndarray  # lõi nội dung
    LN: np.ndarray  # pixel xám nhạt (ứng viên bóng đổ / nét cắt)
    n: np.ndarray  # độ lệch khỏi trục xám (sau khi lọc nhiễu màu)
    ntol: float
    sticker: dict


_K3 = np.ones((3, 3), np.uint8)


def roughness(rgb: np.ndarray) -> np.ndarray:
    """Độ "gồ ghề" cục bộ = |Laplacian| của ảnh xám đã làm mờ nhẹ.

    Bóng đổ là dải chuyển màu mịn -> gần 0. Mép nét, nét cắt mảnh, vân, chữ
    xám có mép sắc -> lớn.
    """
    g = cv2.GaussianBlur(rgb.astype(np.float32).mean(axis=2), (0, 0), 1.0)
    return np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=1))


def gradient_mag(rgb: np.ndarray) -> np.ndarray:
    """Độ dốc cục bộ (mức xám / px) của ảnh xám đã làm mờ nhẹ."""
    g = cv2.GaussianBlur(rgb.astype(np.float32).mean(axis=2), (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def flat_gray_content(d: np.ndarray, LN: np.ndarray, grad: np.ndarray, noise: float, min_px: int) -> np.ndarray:
    """Mảng xám nhạt PHẲNG có mép sắc với nền -> là nội dung (khối xám, chữ xám
    to), không phải bóng đổ. Bóng đổ luôn là dải chuyển màu (có độ dốc) và tan
    dần vào nền; chỗ phẳng của nó (nếu có) không có mép sắc nào với nền trắng.

    Mép sắc: trong vành 5 px quanh mảng có >= 5% pixel sáng hơn hẳn (độ lệch
    nền <= min(md - 8, md / 2), md = trung vị độ lệch của mảng).
    """
    flat = LN & (grad <= max(1.5, 0.5 * noise))
    lab, n = ndi.label(flat, structure=_SQUARE)
    if n == 0:
        return np.zeros_like(LN)
    idx = np.arange(1, n + 1)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    big = np.zeros(n + 1, bool)
    big[1:] = sizes[1:] >= min_px
    if not big.any():
        return np.zeros_like(LN)
    lab = np.where(big[lab], lab, 0)
    df = d.astype(np.float32)
    md = np.zeros(n + 1, np.float32)
    md[1:] = np.nan_to_num(np.asarray(ndi.median(df, lab, index=idx)), nan=0.0)
    ring = ndi.grey_dilation(lab, size=(11, 11))
    ring[lab > 0] = 0
    thr = np.minimum(md - 8.0, md / 2.0)
    sharp = (ring > 0) & (df <= thr[ring])
    cnt_ring = np.bincount(ring.ravel(), minlength=n + 1).astype(np.float64)
    cnt_sharp = np.bincount(ring[sharp], minlength=n + 1).astype(np.float64)
    keep = big & (cnt_sharp >= np.maximum(0.05 * cnt_ring, 3.0))
    keep[0] = False
    return keep[lab]


def flood_wide(passable: np.ndarray, allowed: np.ndarray, seed: Optional[np.ndarray] = None) -> np.ndarray:
    """Loang từ mép ảnh, chỉ đi qua chỗ "rộng": tâm các ô 3x3 toàn pixel đi được.

    Nhờ vậy vùng loang không chui qua khe 1-2 px (chấm sáng ở mép khối nhạt,
    chỗ hở của nét cắt). Cuối cùng nới thêm 1 px vào pixel `allowed` kề bên để
    ăn hết mép khử răng cưa. `seed`: vùng đã chắc là nền, ghép vào trước khi loang.
    """
    core = cv2.erode(passable.astype(np.uint8), _K3) > 0
    if seed is not None:
        core |= seed
    reach = touching_border(core)
    grow = cv2.dilate(reach.astype(np.uint8), _K3) > 0
    return reach | (grow & allowed)


def segment_plain(rgb: np.ndarray, bg: Background, opt: Options) -> Segmentation:
    """Tách nền ngoài và lõi nội dung trên nền đồng màu.

    1. R: loang từ mép ảnh qua pixel giống nền (4-liên thông, lọt cả khe hẹp
       giữa các chi tiết như tóc, lá).
    2. Bóng đổ: pixel xám nhạt (LN) VÀ mịn. Loang tiếp từ R qua chỗ rộng gồm
       pixel nền + bóng mịn -> R2. Nội dung xám có mép sắc, nét cắt mảnh, khối
       nhạt có vân đều không mịn nên không bị loang vào.
    3. Sticker: tìm nét cắt xám mờ chạy quanh nội dung, cách đều, phía trong là
       dải trắng (xem find_sticker). Nếu có: bỏ dải trắng + nét cắt + bóng ngoài.
    4. Bóc tối đa 2 px xám nhạt còn dính ở mép nội dung (chân bóng đổ) để bước
       làm sạch mép tính lại alpha.
    """
    d = color_distance(rgb, bg.color)
    tol = float(opt.bg_tol) if opt.bg_tol is not None else auto_bg_tol(bg)
    h, w = d.shape
    min_px = opt.min_island_px or _auto_min_island(h, w)
    BG = d <= tol
    R = touching_border(BG)
    R2 = R
    LN = np.zeros_like(BG)
    protected = np.zeros_like(BG)
    sticker = {"is_sticker": False, "border_px": 0.0, "support": 0.0}
    nmap = neutral_offset(smooth_chroma(rgb), bg.color)
    ntol = opt.neutral_tol if opt.neutral_tol is not None else max(5.0, 2.0 * bg.noise)
    if bg.light:
        stol = opt.soft_tol if opt.soft_tol is not None else max(4.0, 1.5 * bg.noise)
        LN = (d <= opt.light_tol) & (nmap <= ntol) & ~BG
        protected = flat_gray_content(d, LN, gradient_mag(rgb), bg.noise, max(30, int(2e-5 * h * w)))
        passable = BG | (LN & (roughness(rgb) <= stol) & ~protected)
        R2 = flood_wide(passable, BG | LN, seed=R)
        if opt.border_px is None or opt.border_px > 0:
            sticker, W, outer = find_sticker(bg, d, nmap, ntol, BG, R2, opt, min_px)
            if sticker["is_sticker"]:
                R2 = R2 | W | outer
    K = remove_islands(~R2, min_px)
    if bg.light and K.any():
        keep_gray = cv2.dilate(protected.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        peel = K & LN & ~keep_gray & (depth_in(K) <= 2.0)
        K = K & ~peel
    return Segmentation(d=d, tol=tol, R=R, R2=R2, K=K, LN=LN, n=nmap, ntol=ntol, sticker=sticker)


# ---------------------------------------------------------------------------
# 3. Nhận diện sticker (có viền trắng bao quanh)
# ---------------------------------------------------------------------------


def find_sticker(bg: Background, d: np.ndarray, nmap: np.ndarray, ntol: float, BG: np.ndarray,
                 R2: np.ndarray, opt: Options, min_px: int):
    """Sticker do AI vẽ: nội dung nằm trên miếng giấy trắng (viền trắng dày w),
    mép ngoài miếng giấy là một nét xám mờ (nét cắt), ngoài nữa có thể có bóng.
    Viền trắng trùng màu nền và nét cắt thường đứt quãng, nên không dựa vào việc
    nét cắt khép kín.

    Dấu hiệu dùng: quanh thân nội dung, ở cùng một khoảng cách t, có nét xám mờ
    mà phía trong nó (gần nội dung hơn 2-4 px) là màu trắng. Tỉ lệ chu vi có nét
    như vậy (support) cao (>= 0.35) tại một t nào đó -> sticker, viền = t.
    Bóng đổ không đạt vì phía trong bóng là bóng/nội dung, không phải dải trắng.

    Trả về (info, W = phần dải trắng còn kẹt trong K, outer = nét cắt + bóng ngoài).
    """
    h, w = BG.shape
    info = {"is_sticker": False, "border_px": 0.0, "support": 0.0}
    empty = np.zeros_like(BG)
    K0 = remove_islands(~R2, min_px)
    light = (d <= opt.light_tol) & (nmap <= ntol)
    # thân nội dung: phần không trắng; riêng phần xám nhạt thì bỏ các dải mảnh
    # <= 6 px (nét cắt + chân bóng sát nét), giữ khối xám dày (nội dung xám thật)
    disk3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    thick_light = cv2.morphologyEx((K0 & ~BG & light).astype(np.uint8), cv2.MORPH_OPEN, disk3) > 0
    body = remove_islands((K0 & ~BG & ~light) | thick_light, min_px)
    max_w = int(opt.max_border_frac * min(h, w))
    if body.sum() < 0.002 * h * w or max_w < 7:
        return info, empty, empty
    dK = dist_to(body)
    t_line = max(4.0, 2.0 * bg.noise + 2.0)
    cand = light & (d > t_line) & ~body & (dK >= 3.0)
    # phía trong nét (về phía nội dung 2-4 px) phải là màu trắng
    gy = cv2.Sobel(dK, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(dK, cv2.CV_32F, 1, 0, ksize=3)
    ys, xs = np.nonzero(cand)
    nrm = np.sqrt(gx[ys, xs] ** 2 + gy[ys, xs] ** 2) + 1e-6
    uy, ux = gy[ys, xs] / nrm, gx[ys, xs] / nrm
    ok = np.zeros(len(ys), bool)
    for k in (2.0, 3.0, 4.0):
        qy = np.clip(np.rint(ys - k * uy).astype(np.int64), 0, h - 1)
        qx = np.clip(np.rint(xs - k * ux).astype(np.int64), 0, w - 1)
        ok |= BG[qy, qx]
    line = np.zeros_like(BG)
    line[ys[ok], xs[ok]] = True
    near_line = cv2.dilate(line.astype(np.uint8), _K3) > 0
    zone = ~body & (dK >= 5.5) & (dK < max_w + 0.5)
    t = np.rint(dK[zone]).astype(np.int64)
    total = np.bincount(t, minlength=max_w + 1).astype(np.float64)
    hits = np.bincount(t, weights=near_line[zone].astype(np.float64), minlength=max_w + 1)
    support = hits / np.maximum(total, 1.0)
    support[:6] = 0.0
    peak = int(np.argmax(support))
    info["support"] = round(float(support[peak]), 3)
    if support[peak] < 0.35:
        return info, empty, empty
    # mép trong của nét cắt: t nhỏ nhất có support >= 75% đỉnh (bóng đổ ngay
    # ngoài nét cắt có thể kéo đỉnh ra xa); viền = tới giữa nét cắt
    t_in = int(np.nonzero(support >= 0.75 * support[peak])[0][0])
    best = t_in + 1
    info.update(is_sticker=True, border_px=float(t_in + 1))
    # phần dải trắng còn bị nét cắt bao kín (chưa thông ra nền)
    # (loang qua chỗ rộng >= 3 px để không chui vào chấm sáng của nội dung)
    seed = K0 & BG & (dK >= best - 4.0) & (dK <= best - 1.0)
    seed &= cv2.dilate(line.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    white = K0 & BG
    core = (cv2.erode(white.astype(np.uint8), _K3) > 0) | seed
    lab, n = ndi.label(core, structure=_CROSS)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    W = keep[lab]
    W |= (cv2.dilate(W.astype(np.uint8), _K3) > 0) & white
    # nét cắt: các đoạn nét dài >= 10 px (bỏ chấm lẻ trong nội dung), cách nội
    # dung >= nửa bề rộng viền (viền AI vẽ không đều) + 2 px xám nhạt quanh nó
    free = K0 & ~W & light
    line_c = remove_islands(line & (dK >= 0.5 * best), 10)
    outer = (cv2.dilate(line_c.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & free
    # bóng ngoài nét cắt: xám nhạt nằm xa hơn nét, nối với nền hoặc nét cắt
    oc = free & (dK >= best + 2.0)
    lab, n = ndi.label(oc, structure=_SQUARE)
    touch = oc & ((cv2.dilate((R2 | outer).astype(np.uint8), _K3) > 0))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[touch])] = True
    keep[0] = False
    outer = outer | keep[lab]
    # đoạn nét cắt đậm (AI vẽ nét cắt lúc mờ lúc đậm): mảnh, xám/đen, dài, chạy
    # song song nội dung ở khoảng cách ~ bề rộng viền -> cũng là nét cắt
    rest = K0 & ~W & ~outer
    thick = cv2.morphologyEx(fill_holes(rest).astype(np.uint8), cv2.MORPH_OPEN, disk3) > 0
    d2 = dist_to(thick)
    lab, n = ndi.label(rest & ~thick, structure=_SQUARE)
    if n:
        idx = np.arange(1, n + 1)
        size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        neut = np.asarray(ndi.mean((nmap <= ntol).astype(np.float32), lab, idx))
        mean_d = np.asarray(ndi.mean(d2, lab, idx))
        std_d = np.asarray(ndi.standard_deviation(d2, lab, idx))
        drop = np.zeros(n + 1, bool)
        drop[1:] = (
            (size >= max(30, 2 * best))
            & (neut >= 0.9)
            & (mean_d >= 0.5 * best)
            & (mean_d <= 1.6 * best)
            & (std_d <= max(2.0, 0.15 * best))
        )
        outer = outer | drop[lab]
    return info, W, outer


# ---------------------------------------------------------------------------
# 4. Làm sạch mép: alpha theo mô hình hỗn hợp + khử màu nền
# ---------------------------------------------------------------------------


def refine_edges(
    rgb: np.ndarray,
    K: np.ndarray,
    bgcolor: np.ndarray,
    band: int = 2,
    win: int = 3,
    weak: float = 40.0,
    max_residual: float = 45.0,
    chunk: int = 40000,
    no_source: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính alpha (float32 0..1) và màu đã khử nền (float32) cho lõi K.

    bgcolor: (3,) màu nền chung, hoặc (H, W, 3) màu nền theo từng pixel.
    no_source: pixel K không được dùng làm màu nội dung F (vd. xám nhạt: không
    phân biệt được với bóng đổ, dùng làm F sẽ "giải thích" bóng thành nội dung).

    Mỗi pixel trong dải mép được mô hình hóa: I = a*F + (1-a)*B, với B là màu
    nền và F là màu nội dung. F được chọn trong cửa sổ (2*win+1)^2 quanh pixel,
    trong số các pixel thuộc K, sao cho sai số mô hình nhỏ nhất (ưu tiên F
    tương phản mạnh với nền). Pixel không giải thích được (sai số lớn) mà nằm
    trong K là nội dung thật -> giữ nguyên.
    """
    h, w = K.shape
    I = rgb.astype(np.float32)
    per_pixel_bg = np.ndim(bgcolor) == 3
    Bc = np.asarray(bgcolor, np.float32)

    depth = depth_in(K)
    outd = dist_to(K)
    band_mask = (K & (depth <= band)) | (~K & (outd <= 1.5))

    alpha = K.astype(np.float32)
    color = I.copy()
    F_img = np.zeros_like(I)
    has_F = np.zeros((h, w), bool)

    ys, xs = np.nonzero(band_mask)
    if len(ys):
        offs = np.array([(dy, dx) for dy in range(-win, win + 1) for dx in range(-win, win + 1)])
        Ip = np.pad(I, ((win, win), (win, win), (0, 0)), mode="edge")
        src = K if no_source is None else (K & ~no_source)
        Kp = np.pad(src, win, constant_values=False)
        for s in range(0, len(ys), chunk):
            yy, xx = ys[s : s + chunk], xs[s : s + chunk]
            cy = yy[:, None] + win + offs[None, :, 0]
            cx = xx[:, None] + win + offs[None, :, 1]
            F = Ip[cy, cx]  # (N, M, 3)
            valid = Kp[cy, cx]  # (N, M)
            B = Bc[yy, xx] if per_pixel_bg else np.broadcast_to(Bc, (len(yy), 3))
            BI = (B - I[yy, xx])[:, None, :]  # (N, 1, 3)
            BF = B[:, None, :] - F  # (N, M, 3)
            den = (BF * BF).sum(-1)
            a = np.clip((BI * BF).sum(-1) / np.maximum(den, 1.0), 0.0, 1.0)
            res = np.sqrt(((BI - a[..., None] * BF) ** 2).sum(-1))
            strong = den >= weak * weak
            cost = res - 0.15 * np.sqrt(den)
            cost = np.where(valid & strong, cost, np.inf)
            best = np.argmin(cost, axis=1)
            n = np.arange(len(yy))
            ok = np.isfinite(cost[n, best])
            a_b = a[n, best]
            r_b = res[n, best]
            F_b = F[n, best]
            inK = K[yy, xx]
            explained = ok & (r_b <= max_residual)
            # pixel giải thích được bằng mô hình hỗn hợp -> dùng alpha ước lượng
            sel = explained
            alpha[yy[sel], xx[sel]] = a_b[sel]
            F_img[yy[sel], xx[sel]] = F_b[sel]
            has_F[yy[sel], xx[sel]] = True
            # ngoài K mà không giải thích được -> nền
            out_bad = ~explained & ~inK
            alpha[yy[out_bad], xx[out_bad]] = 0.0
            # trong K mà không giải thích được (hoặc tương phản yếu) -> nội dung thật, giữ 1

    # Lõi cứng: sâu hơn dải mép, hoặc alpha >= 0.5. Pixel mờ chỉ được giữ nếu
    # sát lõi cứng (<= 1 px) - đó là khử răng cưa thật; xa hơn là bóng/quầng.
    hard = K & ((depth > band) | (alpha >= 0.5))
    near_hard = cv2.dilate(hard.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha[~near_hard] = 0.0
    alpha[alpha < 0.04] = 0.0

    # Khử màu nền khỏi pixel mép: I = aF + (1-a)B  ->  F_est = (I - (1-a)B) / a
    m = (alpha > 0) & (alpha < 0.999) & has_F
    if m.any():
        aa = alpha[m][:, None]
        B = Bc[m] if per_pixel_bg else Bc[None, :]
        est = np.clip((I[m] - (1.0 - aa) * B) / np.maximum(aa, 1e-3), 0, 255)
        t = np.clip((aa - 0.3) / 0.4, 0.0, 1.0)
        color[m] = F_img[m] * (1.0 - t) + est * t
    return alpha, color


# ---------------------------------------------------------------------------
# 5. Dựng sticker: viền đều, mép mịn
# ---------------------------------------------------------------------------


def build_sticker(alpha: np.ndarray, color: np.ndarray, width: float, border_color, pad: int):
    """Đặt nội dung lên một miếng sticker có viền dày `width` px.

    Miếng giấy = nội dung (đã lấp lỗ) nới đều r px, rồi "đóng" bán kính r để
    lấp các khe lõm hẹp giữa chi tiết -> đường cắt trơn như sticker thật:
        closing(dilate(core, r), r) = erode(dilate(core, 2r), r)
    Alpha ở mép tính từ khoảng cách nên mịn, không răng cưa.
    """
    r = float(width)
    extra = int(math.ceil(2 * r)) + 2  # lề tạm để phép nới không bị cắt ở mép ảnh
    P = pad + extra
    alpha_p = np.pad(alpha, P)
    color_p = np.pad(color, ((P, P), (P, P), (0, 0)), mode="edge")
    core = fill_holes(alpha_p >= 0.5)
    big = fill_holes(dist_to(core) <= 2.0 * r)
    # depth_in(big) ~ khoảng cách tới mép ngoài (+0.5 px); alpha = clip(depth - r)
    sa = np.clip(depth_in(big) - r, 0.0, 1.0)
    sa[core] = 1.0
    bc = np.asarray(border_color, np.float32)
    a3 = alpha_p[..., None]
    rgb = color_p * a3 + bc * (1.0 - a3)
    out_a = np.maximum(sa, alpha_p)
    crop = (slice(extra, -extra), slice(extra, -extra))
    return out_a[crop], rgb[crop]


# ---------------------------------------------------------------------------
# Xử lý vùng nền bị bao kín (lòng chữ O, khe giữa tay và thân...)
# ---------------------------------------------------------------------------


def enclosed_background(seg: Segmentation, K: np.ndarray, min_px: int):
    E = K & (seg.d <= seg.tol)
    lab, n = ndi.label(E, structure=_CROSS)
    if n == 0:
        return lab, np.zeros(1, bool)
    sizes = np.bincount(lab.ravel())
    ok = sizes >= min_px
    ok[0] = False
    return lab, ok


def remove_pockets(
    K: np.ndarray, d: np.ndarray, tol: float, neutral: np.ndarray, max_depth: float = 3.0, contrast: float = 40.0
):
    """Bỏ "túi nền" nhỏ bị kẹt ở mép: đầu các khe hẹp giữa chi tiết (lông, tóc,
    lá) - nền lọt vào nhưng vùng loang không tới được vì khe chỉ rộng 1 px.

    Túi = mảng pixel màu nền nằm trong K, nhỏ, cách nền ngoài <= max_depth px,
    và bị bao bởi nội dung tương phản rõ với nền (trung vị độ lệch >= contrast).
    Chấm sáng trong khối nhạt (bọt sóng, mây) có xung quanh cũng nhạt -> giữ.
    Chấm trắng thật nằm sâu trong design (đốm sáng mắt...) không bị đụng tới.
    """
    h, w = K.shape
    pocket_max = int(max(64, 1e-4 * h * w))
    cand = K & (d <= tol) & neutral
    lab, n = ndi.label(cand, structure=_SQUARE)
    if n == 0:
        return K, 0
    idx = np.arange(1, n + 1)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    depth = depth_in(K)
    mins = np.asarray(ndi.minimum(depth, lab, index=idx))
    # vành 1-2 px quanh mỗi túi (trong K, ngoài túi) -> độ tương phản xung quanh
    ring_lab = ndi.grey_dilation(lab, size=(5, 5))
    ring_lab[~K | cand] = 0
    med = np.asarray(ndi.median(d.astype(np.float32), ring_lab, index=idx))
    med = np.nan_to_num(med, nan=0.0)
    drop = np.zeros(n + 1, bool)
    drop[1:] = (sizes[1:] <= pocket_max) & (mins <= max_depth) & (med >= contrast)
    return K & ~drop[lab], int(drop.sum())


# ---------------------------------------------------------------------------
# Hàm chính
# ---------------------------------------------------------------------------


def _auto_min_island(h: int, w: int) -> int:
    return int(max(24, 4e-6 * h * w))


def process(
    rgba: np.ndarray,
    opt: Optional[Options] = None,
    ai_predict: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    keep_debug: bool = False,
) -> Result:
    """Tách nền một ảnh.

    rgba: uint8 HxWx4 (RGB + alpha; ảnh không có alpha thì alpha = 255).
    ai_predict: hàm (rgb uint8) -> xác suất nội dung float32 HxW, hoặc None.
    """
    opt = opt or Options()
    t0 = time.time()
    rgb = np.ascontiguousarray(rgba[..., :3])
    a_in = rgba[..., 3]
    h, w = rgb.shape[:2]
    min_px = opt.min_island_px or _auto_min_island(h, w)
    bg = estimate_background(rgb, a_in)
    report = {
        "size": [w, h],
        "background": {
            "color": [int(round(c)) for c in bg.color],
            "plain_share": round(bg.share, 3),
            "noise": round(bg.noise, 1),
            "transparent_input": bg.transparent,
        },
    }
    debug: dict = {}

    use_ai = opt.ai == "on" or (opt.ai == "auto" and (opt.holes == "ai" or (not bg.plain and not bg.transparent)))
    prob = None
    if use_ai:
        if ai_predict is None:
            if opt.ai == "on" or opt.holes == "ai" or not bg.plain:
                raise RuntimeError(
                    "Ảnh cần model AI (nền không đồng màu hoặc --holes ai) nhưng model chưa sẵn sàng. "
                    "Cài onnxruntime và bật --ai on."
                )
        else:
            prob = ai_predict(rgb).astype(np.float32)
    report["ai_used"] = prob is not None

    sticker_info = {"is_sticker": False, "border_px": 0.0, "support": 0.0}

    if bg.transparent:
        # Ảnh đã trong suốt: chỉ dọn mép (bỏ quầng mờ xa lõi, mảnh vụn).
        alpha = a_in.astype(np.float32) / 255.0
        hard = alpha >= 0.5
        near = cv2.dilate(hard.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        alpha[~near] = 0.0
        color = rgb.astype(np.float32)
        K = hard
        report["path"] = "transparent-input"
    elif bg.plain:
        seg = segment_plain(rgb, bg, opt)
        report["bg_tol"] = round(seg.tol, 1)
        sticker_info = seg.sticker
        K = seg.K.copy()
        is_sticker_input = sticker_info["is_sticker"]
        if not is_sticker_input:
            # Không phải sticker: phần xám nhạt bị coi là bóng đổ (R2 ngoài R) mà
            # AI (nếu có) chắc chắn là nội dung thì cứu lại.
            if prob is not None:
                lost = seg.R2 & ~seg.R & ~K
                lab, n = ndi.label(lost, structure=_SQUARE)
                if n:
                    mean_p = ndi.mean(prob, lab, index=np.arange(1, n + 1))
                    sizes = np.bincount(lab.ravel())[1:]
                    rescue = np.zeros(n + 1, bool)
                    rescue[1:] = (np.asarray(mean_p) >= 0.6) & (sizes >= min_px)
                    K |= rescue[lab]
        # vùng nền bị bao kín
        holes_removed = 0
        if opt.holes in ("remove", "ai"):
            lab, ok = enclosed_background(seg, K, max(min_px, 50))
            if ok.any():
                if opt.holes == "ai" and prob is not None:
                    n = len(ok) - 1
                    mean_p = np.asarray(ndi.mean(prob, lab, index=np.arange(1, n + 1)))
                    ok[1:] &= mean_p < 0.35
                drop = ok[lab]
                holes_removed = int(ok.sum())
                K &= ~drop
        report["holes_removed"] = holes_removed
        K, pockets = remove_pockets(K, seg.d, 2.0 * seg.tol, seg.n <= seg.ntol)
        report["pockets_removed"] = pockets
        K = remove_islands(K, min_px)
        alpha, color = refine_edges(rgb, K, bg.color, band=opt.edge_band, max_residual=max(20.0, 4.0 * bg.noise + 10.0))
        report["path"] = "plain-background"
        if keep_debug:
            debug.update(R=seg.R, R2=seg.R2, K=K)
    else:
        if prob is None:
            raise RuntimeError(
                "Nền ảnh không đồng màu (ảnh chụp, gradient, hoa văn): cần model AI. "
                "Cài onnxruntime rồi chạy lại với --ai on."
            )
        # Nền phức tạp (ảnh chụp, gradient): AI quyết định vùng nội dung,
        # màu nền tại mép lấy từ vùng nền lân cận.
        K = prob >= 0.5
        K = remove_islands(K, min_px)
        bgmask = prob <= 0.1
        ks = max(15, int(0.02 * min(h, w)) | 1)
        wgt = bgmask.astype(np.float32)
        num = cv2.blur(rgb.astype(np.float32) * wgt[..., None], (ks, ks))
        den = cv2.blur(wgt, (ks, ks))
        fallback = np.median(rgb[bgmask], axis=0) if bgmask.any() else bg.color
        B = np.where((den > 1e-3)[..., None], num / np.maximum(den, 1e-3)[..., None], fallback)
        alpha, color = refine_edges(rgb, K, B.astype(np.float32), band=opt.edge_band)
        report["path"] = "ai-mask"

    # bỏ mảnh vụn còn sót
    keep = remove_islands(alpha > 0, min_px)
    alpha[~keep] = 0.0

    want_sticker = opt.mode == "sticker" or (opt.mode == "auto" and sticker_info["is_sticker"])
    border = 0.0
    if want_sticker:
        if opt.border_px is not None:
            border = float(opt.border_px)
        elif sticker_info["is_sticker"]:
            border = float(sticker_info["border_px"])
        else:
            border = max(4.0, round(0.012 * min(h, w), 1))
    report["sticker"] = {**sticker_info, "output_border_px": border}

    if want_sticker and border > 0:
        pad = opt.pad if opt.pad is not None else int(math.ceil(border)) + 3
        out_a, out_rgb = build_sticker(alpha, color, border, opt.border_color, pad)
        report["mode"] = "sticker"
        report["pad_px"] = pad
    else:
        pad = opt.pad or 0
        out_a, out_rgb = alpha, color
        if pad:
            out_a = np.pad(out_a, pad)
            out_rgb = np.pad(out_rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        report["mode"] = "cutout"
        report["pad_px"] = pad

    a8 = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)
    rgb8 = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    rgb8[a8 == 0] = 0  # pixel trong suốt hoàn toàn: không giữ màu rác
    out = np.dstack([rgb8, a8])
    report["seconds"] = round(time.time() - t0, 2)
    if keep_debug:
        debug["alpha"] = alpha
    return Result(rgba=out, report=report, debug=debug)
