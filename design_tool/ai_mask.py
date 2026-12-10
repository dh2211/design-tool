"""Model AI tách nền (BiRefNet, giấy phép MIT) chạy local bằng onnxruntime.

AI chỉ cần khi: nền ảnh không đồng màu (ảnh chụp, gradient), hoặc muốn AI quyết
định vùng nền bị bao kín (--holes ai), hoặc cứu các mảng nhạt sát nền. Với design
trên nền trắng/đồng màu, thuật toán màu trong bgremove.py tự làm được, không
cần AI.

Model tải một lần về thư mục cache (mặc định ~/.cache/design-tool/models) và
kiểm tra MD5. Bản "lite" ~224 MB (~11 giây/ảnh CPU, ~6.5 GB RAM), bản "full"
~973 MB (~18 giây/ảnh CPU, ~9 GB RAM). Có GPU NVIDIA + onnxruntime-gpu thì
nhanh hơn nhiều.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELS = {
    "lite": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "4fab47adc4ff364be1713e97b7e66334",
        "birefnet-general-lite.onnx",
    ),
    "full": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
        "7a35a0141cbbc80de11d9c9a28f52697",
        "birefnet-general.onnx",
    ),
}

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def cache_dir() -> Path:
    env = os.environ.get("DESIGN_TOOL_CACHE")
    if env:
        return Path(env)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "design-tool" / "models"
    return Path.home() / ".cache" / "design-tool" / "models"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_model(name: str) -> Path:
    """Trả về đường dẫn file .onnx; tải về nếu chưa có. `name` = lite | full | đường dẫn."""
    if name not in MODELS:
        p = Path(name)
        if not p.is_file():
            raise FileNotFoundError(f"Không thấy file model: {name}")
        return p
    url, md5, fname = MODELS[name]
    target = cache_dir() / fname
    if target.is_file() and _md5(target) == md5:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    print(f"Đang tải model AI '{name}' (một lần duy nhất) ...", file=sys.stderr)

    def hook(blocks, bs, total):
        if total > 0 and blocks % 200 == 0:
            print(f"  {min(100, blocks * bs * 100 // total)}%", file=sys.stderr)

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    got = _md5(tmp)
    if got != md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Model tải về bị lỗi (MD5 {got} khác {md5}). Thử lại.")
    tmp.replace(target)
    return target


class AIMasker:
    """Bọc phiên onnxruntime; tạo một lần, dùng cho nhiều ảnh."""

    def __init__(self, model: str = "lite"):
        try:
            import onnxruntime as ort  # import muộn: không cài cũng chạy được phần không-AI
        except ImportError as e:
            raise RuntimeError(
                "Chưa cài onnxruntime (cần cho model AI). Chạy: pip install -r requirements-ai.txt"
            ) from e

        path = ensure_model(model)
        so = ort.SessionOptions()
        # tắt arena/mem-pattern: tránh RAM phình dần khi xử lý nhiều ảnh liên tiếp
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), so, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.size = (int(shape[3]), int(shape[2])) if isinstance(shape[2], int) else (1024, 1024)
        self.providers = self.session.get_providers()

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA if w > self.size[0] else cv2.INTER_CUBIC)
        x = x.astype(np.float32) / max(float(x.max()), 1.0)
        x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0]
        pred = 1.0 / (1.0 + np.exp(-out[0, 0]))
        lo, hi = float(pred.min()), float(pred.max())
        pred = (pred - lo) / max(hi - lo, 1e-6)
        return cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
