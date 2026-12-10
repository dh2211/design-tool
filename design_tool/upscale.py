"""Phóng to design (upscale) lên khổ in, giữ nền trong suốt và mép sắc.

Mô hình AI: Real-ESRGAN (BSD-3-Clause) chạy bằng ncnn. Máy có GPU hỗ trợ Vulkan
(NVIDIA, AMD, Intel, kể cả card đời cũ như Quadro K620) thì chạy GPU, không có thì
chạy CPU. Không cần cài CUDA hay PyTorch.

Các bước cho một design RGBA:
1. Cắt sát nội dung (bỏ phần trong suốt thừa quanh design).
2. Tính kích thước đích: vừa vùng in (mặc định khổ 3000x4000, design rộng/cao tối đa
   90% khổ và cách mép khổ ít nhất 150 px).
3. Loang màu của design ra vùng trong suốt. Nhờ vậy mô hình không nhìn thấy "mép giả"
   giữa design và màu nền ẩn, nên mép sau khi phóng không bị viền trắng/đen.
4. Phóng phần màu (RGB) bằng mô hình AI, chia ô có chồng mép để không lộ đường nối,
   bỏ qua các ô trong suốt hoàn toàn cho nhanh.
5. Phóng kênh trong suốt (alpha) bằng mô hình nhanh để mép sắc, không răng cưa; chỉ chạy
   AI ở các ô có mép, ô toàn đục hoặc toàn trong suốt lấy thẳng giá trị.
6. Thu về đúng kích thước đích, làm sạch alpha gần 0 hoặc gần 255.
7. Đặt lên khổ in trong suốt: giữa theo chiều ngang; theo chiều dọc ở vị trí ngực áo
   (mép trên design ở 11% chiều cao khổ), hoặc giữa, hoặc sát lề trên.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Bản ncnn chính thức của Real-ESRGAN v0.2.5.0 (chỉ lấy thư mục models/ trong file zip).
ZIP_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
    "realesrgan-ncnn-vulkan-20220424-ubuntu.zip"
)
ZIP_SHA256 = "e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96"
FILE_SHA256 = {
    "realesrgan-x4plus.param": "35330ececcea33b6c397a72548e788d5d53becee4734c50b7fada36e89f10a86",
    "realesrgan-x4plus.bin": "713ee713b0353afaa27976f0563a64a5043bd70b9bd8936c2e26e25ebcdbcddf",
    "realesrgan-x4plus-anime.param": "2b8fb6e0ae4d2d85704ca08c119a2f5ea40add4f2ecd512eb7f4cd44b6127ed4",
    "realesrgan-x4plus-anime.bin": "fe01c269cfd10cdef8e018ab66ebe750cf79c7af4d1f9c16c737e1295229bacc",
}


@dataclass(frozen=True)
class ModelInfo:
    key: str
    file: str  # tiền tố file trong models/
    scale: int
    heavy: bool  # mô hình nặng (RRDB): chia ô nhỏ hơn
    bundled: bool  # có sẵn trong repo; False = tải từ bản phát hành chính thức khi cần
    note: str


MODELS = {
    "general": ModelInfo("general", "realesr-general-x4v3", 4, False, True,
                         "đa dụng, nhanh, giữ vân/chi tiết (mặc định)"),
    "anime": ModelInfo("anime", "realesrgan-x4plus-anime", 4, True, False,
                       "hoạt hình, nét phẳng: nét rất sắc; chậm hơn general khoảng 8 lần"),
    "best": ModelInfo("best", "realesrgan-x4plus", 4, True, False,
                      "mô hình lớn, mịn hơn, có thể làm mất vân nhỏ; chậm hơn general khoảng 25 lần"),
    "fast": ModelInfo("fast", "realesr-animevideov3-x4", 4, False, True,
                      "rất nhanh; mặc định dùng để phóng kênh trong suốt (alpha)"),
}


@dataclass
class UpscaleOptions:
    size: tuple[int, int] = (3000, 4000)  # khổ in (rộng, cao)
    canvas: bool = True  # False: chỉ xuất design đã phóng, không đặt lên khổ
    fill: float = 0.90  # design chiếm tối đa 90% chiều rộng/cao khổ
    margin: int = 150  # lề an toàn tối thiểu (px)
    place: str = "chest"  # chest | center | top
    chest_ratio: float = 0.11  # vị trí ngực: mép trên design ở 11% chiều cao khổ
    model: str = "general"
    alpha_model: str = "fast"  # tên mô hình, hoặc "cubic" (không dùng AI cho alpha)
    gpu: str = "auto"  # auto | on | off
    gpu_id: int | None = None  # None = tự chọn
    tile: int | None = None  # cạnh ô (px ảnh vào); mặc định tự chọn
    tile_pad: int = 16  # số px ngữ cảnh mỗi phía của ô
    crop_alpha: int = 10  # cắt sát nội dung có alpha > ngưỡng này (âm = không cắt)
    bleed_alpha: int = 16  # pixel có alpha >= ngưỡng này giữ màu thật, còn lại loang màu
    target: tuple[int, int] | None = None  # ép kích thước design (rộng, cao), bỏ qua tính vừa khổ
    verbose: bool = True


@dataclass
class UpscaleResult:
    rgba: np.ndarray
    report: dict = field(default_factory=dict)


# ---------------------------------------------------------------- mô hình ncnn


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(info: ModelInfo, models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:
    """Trả về (param, bin); tải từ bản phát hành chính thức của Real-ESRGAN nếu thiếu."""
    param = models_dir / f"{info.file}.param"
    binf = models_dir / f"{info.file}.bin"
    if param.exists() and binf.exists():
        return param, binf
    if info.bundled:
        raise RuntimeError(
            f"Thiếu file mô hình {param.name}/{binf.name} trong thư mục {models_dir}. "
            "Hãy tải lại đầy đủ repo design-tool."
        )
    print(f"Mô hình '{info.key}' chưa có trên máy, đang tải từ trang phát hành Real-ESRGAN "
          "(~47 MB, chỉ tải 1 lần)...", flush=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "realesrgan-ncnn.zip"
        try:
            with urllib.request.urlopen(ZIP_URL, timeout=60) as r, open(zpath, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
        except Exception as e:  # mạng lỗi, bị chặn...
            raise RuntimeError(f"Không tải được mô hình: {e}. Kiểm tra mạng rồi chạy lại.") from e
        if _sha256(zpath) != ZIP_SHA256:
            raise RuntimeError("File mô hình tải về bị sai (mã kiểm tra không khớp), đã bỏ.")
        with zipfile.ZipFile(zpath) as z:
            for name, digest in FILE_SHA256.items():
                data = z.read(f"models/{name}")
                if hashlib.sha256(data).hexdigest() != digest:
                    raise RuntimeError(f"File {name} trong gói tải về không đúng, đã bỏ.")
                part = models_dir / (name + ".part")
                part.write_bytes(data)
                os.replace(part, models_dir / name)
    print("Đã tải xong mô hình.", flush=True)
    return param, binf


_GPUS: list | None = None


def list_gpus() -> list[tuple[int, str, int]]:
    """Các thiết bị Vulkan ncnn nhìn thấy: (id, tên, loại). Loại 3 = GPU giả lập bằng CPU."""
    global _GPUS
    if _GPUS is None:
        _GPUS = []
        try:
            import ncnn

            for i in range(int(ncnn.get_gpu_count())):
                info = ncnn.get_gpu_info(i)
                _GPUS.append((i, str(info.device_name()), int(info.type())))
        except Exception:
            _GPUS = []
    return _GPUS


def pick_gpu(gpu: str, gpu_id: int | None) -> int | None:
    """Chọn GPU. auto bỏ qua thiết bị giả lập bằng CPU (chạy CPU thẳng còn nhanh hơn)."""
    if gpu == "off":
        return None
    gpus = list_gpus()
    if gpu_id is not None:
        if any(g[0] == gpu_id for g in gpus):
            return gpu_id
        if gpu == "on":
            raise RuntimeError(f"Không có GPU số {gpu_id}. GPU tìm thấy: {gpus or 'không có'}")
        return None
    real = [g for g in gpus if g[2] != 3]
    if real:
        return real[0][0]
    if gpu == "on":
        if gpus:
            return gpus[0][0]
        raise RuntimeError("Không tìm thấy GPU hỗ trợ Vulkan (--gpu on). Dùng --gpu off để chạy bằng CPU.")
    return None


def gpu_name(gpu_id: int) -> str:
    for i, name, _kind in list_gpus():
        if i == gpu_id:
            return name
    return "?"


class Upscaler:
    """Một mô hình Real-ESRGAN đã nạp, chạy theo ô (tile)."""

    def __init__(self, key: str, gpu: str = "auto", gpu_id: int | None = None, tile: int | None = None,
                 tile_pad: int = 16, models_dir: Path = MODELS_DIR):
        try:
            import ncnn
        except ImportError as e:
            raise RuntimeError("Chưa cài ncnn. Chạy: pip install -r requirements.txt") from e
        if key not in MODELS:
            raise ValueError(f"không có mô hình '{key}', chọn: {', '.join(MODELS)}")
        self._ncnn = ncnn
        self.info = MODELS[key]
        self.scale = self.info.scale
        self.tile_pad = tile_pad
        self._tile_user = tile
        self.param, self.bin = ensure_model(self.info, models_dir)
        picked = pick_gpu(gpu, gpu_id)
        self.gpu_id = picked if picked is not None else -1
        self._load(picked is not None)

    def _load(self, use_gpu: bool) -> None:
        net = self._ncnn.Net()
        net.opt.use_vulkan_compute = bool(use_gpu)
        if use_gpu:
            net.set_vulkan_device(self.gpu_id)
        net.opt.use_fp16_packed = True
        net.opt.use_fp16_storage = True
        net.opt.use_fp16_arithmetic = False  # giữ độ chính xác như bản realesrgan-ncnn-vulkan
        if net.load_param(str(self.param)) != 0 or net.load_model(str(self.bin)) != 0:
            raise RuntimeError(f"Không đọc được file mô hình {self.param.name}")
        self.net = net
        self.use_gpu = bool(use_gpu)
        if self._tile_user:
            self.tile = int(self._tile_user)
        elif self.info.heavy:
            self.tile = 128 if use_gpu else 192
        else:
            self.tile = 256 if use_gpu else 384

    @property
    def device(self) -> str:
        return f"GPU {gpu_name(self.gpu_id)}" if self.use_gpu else "CPU"

    def _infer(self, rgb: np.ndarray) -> np.ndarray:
        ncnn = self._ncnn
        h, w = rgb.shape[:2]
        mat = ncnn.Mat.from_pixels(np.ascontiguousarray(rgb).tobytes(), ncnn.Mat.PixelType.PIXEL_RGB, w, h)
        mat.substract_mean_normalize([], [1 / 255.0] * 3)
        ex = self.net.create_extractor()
        ex.input("data", mat)
        ret, out = ex.extract("output")
        if ret != 0:
            raise RuntimeError(f"ncnn lỗi khi chạy mô hình (mã {ret})")
        arr = np.array(out)  # 3 x H x W, khoảng 0..1
        if arr.shape != (3, h * self.scale, w * self.scale):
            raise RuntimeError(f"kết quả mô hình sai kích thước {arr.shape}")
        return arr.transpose(1, 2, 0)

    def run(self, rgb: np.ndarray, need: np.ndarray | None = None, label: str = "",
            base: np.ndarray | None = None, tile: int | None = None, gray: bool = False) -> np.ndarray:
        """Phóng x scale ảnh RGB uint8; trả về uint8 (H*s, W*s, 3), hoặc (H*s, W*s) nếu gray.

        need: mask bool (H, W); ô nào (kể cả phần ngữ cảnh) không chạm pixel cần thì bỏ qua.
        base: giá trị uint8 cho các ô bỏ qua (mặc định 0). tile: cạnh ô riêng cho lần chạy này.
        gray: ảnh vào là ảnh xám lặp 3 kênh; kết quả lấy trung bình 3 kênh.
        """
        try:
            return self._run(rgb, need, label, base, tile, gray)
        except Exception as e:
            if not self.use_gpu:
                raise
            print(f"\n  GPU lỗi ({e}); chuyển sang chạy bằng CPU.", flush=True)
            self._load(False)
            return self._run(rgb, need, label, base, tile, gray)

    def _run(self, rgb, need, label, base, tile, gray):
        s, p = self.scale, self.tile_pad
        t = int(tile or self.tile)
        h, w = rgb.shape[:2]
        border = cv2.BORDER_REFLECT_101 if min(h, w) > p else cv2.BORDER_REPLICATE
        src = cv2.copyMakeBorder(rgb, p, p, p, p, border)
        shape = (h * s, w * s) if gray else (h * s, w * s, 3)
        out = np.array(base, np.uint8, copy=True).reshape(shape) if base is not None else np.zeros(shape, np.uint8)
        tiles = [(y, x) for y in range(0, h, t) for x in range(0, w, t)]
        if need is not None:
            pad_need = cv2.dilate(need.astype(np.uint8), np.ones((2 * p + 1, 2 * p + 1), np.uint8)) > 0
            tiles = [(y, x) for (y, x) in tiles if pad_need[y:y + t, x:x + t].any()]
        t0 = last = time.time()
        for i, (y, x) in enumerate(tiles, 1):
            y1, x1 = min(y + t, h), min(x + t, w)
            res = self._infer(src[y:y1 + 2 * p, x:x1 + 2 * p])
            res = res[p * s:p * s + (y1 - y) * s, p * s:p * s + (x1 - x) * s]
            if gray:
                res = res.mean(axis=2)
            out[y * s:y1 * s, x * s:x1 * s] = np.clip(res * 255.0 + 0.5, 0, 255).astype(np.uint8)
            if label and time.time() - last > 1.0:
                last = time.time()
                print(f"\r  {label}: {100 * i // len(tiles)}%   ", end="", flush=True)
        if label and tiles:
            print(f"\r  {label}: xong ({time.time() - t0:.1f}s)   ", flush=True)
        return out


_CACHE: dict = {}


def get_upscaler(key: str, opt: UpscaleOptions) -> Upscaler:
    k = (key, opt.gpu, opt.gpu_id, opt.tile, opt.tile_pad)
    if k not in _CACHE:
        _CACHE[k] = Upscaler(key, opt.gpu, opt.gpu_id, opt.tile, opt.tile_pad)
    return _CACHE[k]


# ---------------------------------------------------------------- xử lý ảnh


def content_box(alpha: np.ndarray, thr: int) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(alpha > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bleed_colors(rgb: np.ndarray, alpha: np.ndarray, thr: int) -> np.ndarray:
    """Loang màu: pixel gần như trong suốt lấy màu của pixel design gần nhất."""
    known = alpha >= thr
    if known.all() or not known.any():
        return rgb
    dist, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    out = rgb[iy, ix]
    # Làm mềm vùng xa mép để mô hình không thấy "sọc" do loang (vùng này alpha = 0, không lộ ra).
    far = dist > 6
    if far.any():
        soft = cv2.GaussianBlur(out, (0, 0), 3)
        out[far] = soft[far]
    return out


def fit_size(w: int, h: int, opt: UpscaleOptions) -> tuple[int, int]:
    """Kích thước design khi đặt vừa vùng in của khổ."""
    if opt.target:
        return opt.target
    W, H = opt.size
    max_w = min(W * opt.fill, W - 2 * opt.margin)
    max_h = min(H * opt.fill, H - 2 * opt.margin)
    s = min(max_w / w, max_h / h)
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def place_on_canvas(design: np.ndarray, opt: UpscaleOptions) -> tuple[np.ndarray, tuple[int, int]]:
    W, H = opt.size
    th, tw = design.shape[:2]
    canvas = np.zeros((H, W, 4), np.uint8)
    x = (W - tw) // 2
    rem = H - th
    if opt.place == "center" or rem < 2 * opt.margin:
        y = rem // 2
    elif opt.place == "top":
        y = opt.margin
    else:  # chest
        y = int(np.clip(int(H * opt.chest_ratio), opt.margin, rem - opt.margin))
    canvas[y:y + th, x:x + tw] = design
    return canvas, (x, y)


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    if (iw, ih) == (w, h):
        return img
    interp = cv2.INTER_AREA if (w <= iw and h <= ih) else cv2.INTER_LANCZOS4
    return cv2.resize(img, (w, h), interpolation=interp)


def upscale_rgba(rgba: np.ndarray, opt: UpscaleOptions | None = None) -> UpscaleResult:
    """Phóng design RGBA lên khổ in. Trả về RGBA uint8 (cả khổ in, hoặc chỉ design nếu canvas=False)."""
    opt = opt or UpscaleOptions()
    t0 = time.time()
    rep: dict = {}
    box = content_box(rgba[..., 3], opt.crop_alpha)
    if box is None:
        raise ValueError("ảnh trong suốt hoàn toàn, không có gì để phóng")
    cx0, cy0, cx1, cy1 = box
    cw, ch = cx1 - cx0, cy1 - cy0
    tw, th = fit_size(cw, ch, opt)  # kích thước design tính theo đúng phần nội dung
    sx, sy = tw / cw, th / ch
    scale = max(sx, sy)
    # phóng cả vài px quanh nội dung (ngữ cảnh cho mép mềm), sau đó cắt lại đúng phần nội dung
    m = 4 if opt.crop_alpha >= 0 else 0
    x0, y0 = max(0, cx0 - m), max(0, cy0 - m)
    x1, y1 = min(rgba.shape[1], cx1 + m), min(rgba.shape[0], cy1 + m)
    src = rgba[y0:y1, x0:x1]
    h, w = src.shape[:2]
    fw, fh = max(tw, int(round(w * sx))), max(th, int(round(h * sy)))
    ox = min(int(round((cx0 - x0) * sx)), fw - tw)
    oy = min(int(round((cy0 - y0) * sy)), fh - th)
    rep.update(input_size=[int(rgba.shape[1]), int(rgba.shape[0])], content_box=[cx0, cy0, cx1, cy1],
               design_size=[tw, th], scale=round(scale, 3))
    alpha = src[..., 3]
    opaque = bool((alpha == 255).all())
    rgb = bleed_colors(src[..., :3].copy(), alpha, opt.bleed_alpha)
    if scale <= 1.0:
        out_rgb, out_a = _resize(rgb, fw, fh), _resize(alpha, fw, fh)
        rep["model"] = "không dùng AI (ảnh gốc đã đủ lớn)"
    else:
        up = get_upscaler(opt.model, opt)
        rep.update(model=opt.model, device=up.device)
        lbl = f"phóng màu ({opt.model}, {up.device})" if opt.verbose else ""
        big_rgb = up.run(rgb, None if opaque else alpha > 0, label=lbl)
        s = up.scale
        if opaque:
            big_a = None
        elif opt.alpha_model == "cubic" or opt.alpha_model not in MODELS:
            big_a = cv2.resize(alpha, (w * s, h * s), interpolation=cv2.INTER_CUBIC)
        else:
            aup = get_upscaler(opt.alpha_model, opt)
            k = np.ones((3, 3), np.uint8)
            # chỉ chạy AI ở các ô có mép (alpha thay đổi); ô toàn 0 hoặc toàn 255 lấy thẳng giá trị
            edge = cv2.dilate(alpha, k) != cv2.erode(alpha, k)
            base = cv2.resize(alpha, (w * aup.scale, h * aup.scale), interpolation=cv2.INTER_NEAREST)
            big_a = aup.run(np.repeat(alpha[..., None], 3, axis=2), edge, gray=True, base=base,
                            tile=opt.tile or 192, label="phóng mép trong suốt" if opt.verbose else "")
        if scale > s:
            rep["warning"] = (f"ảnh gốc nhỏ ({w}x{h}px) phải phóng x{scale:.1f}, quá x{s} của mô hình; "
                              "chất lượng có thể chưa đủ đẹp để in")
        out_rgb = _resize(big_rgb, fw, fh)
        out_a = np.full((fh, fw), 255, np.uint8) if big_a is None else _resize(big_a, fw, fh)
    out_rgb = out_rgb[oy:oy + th, ox:ox + tw]
    out_a = out_a[oy:oy + th, ox:ox + tw]
    a = out_a.copy()
    a[a < 8] = 0
    a[a > 247] = 255
    design = np.dstack([out_rgb, a])
    design[a == 0, :3] = 0
    if opt.canvas:
        canvas, pos = place_on_canvas(design, opt)
        rep.update(canvas=list(opt.size), position=list(pos), place=opt.place)
        result = canvas
    else:
        result = design
    rep["seconds"] = round(time.time() - t0, 2)
    return UpscaleResult(result, rep)


def parse_size(s: str) -> tuple[int, int]:
    try:
        w, h = s.lower().replace("×", "x").split("x")
        w, h = int(w), int(h)
        if w < 16 or h < 16:
            raise ValueError
        return w, h
    except ValueError:
        raise ValueError("kích thước dạng RỘNGxCAO, ví dụ 3000x4000") from None
