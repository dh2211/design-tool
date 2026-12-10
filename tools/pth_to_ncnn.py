#!/usr/bin/env python3
"""Chuyển mô hình Real-ESRGAN kiểu SRVGGNetCompact (.pth) sang ncnn (.param + .bin).

KHÔNG cần cài PyTorch: file .pth (định dạng zip) được đọc bằng một bộ giải pickle
giới hạn, chỉ cho phép đúng các kiểu dữ liệu tensor (không chạy mã lạ trong file).

Kiến trúc (Real-ESRGAN, BSD-3-Clause, Xintao Wang):
  conv3x3 -> PReLU -> [conv3x3 -> PReLU] x num_conv -> conv3x3 (3*s*s kênh)
  -> PixelShuffle(s), cộng với ảnh vào phóng to kiểu láng giềng gần nhất (nearest).

Ví dụ (mô hình "general" của design-tool, denoise 0.5 như mặc định của Real-ESRGAN):
  python tools/pth_to_ncnn.py realesr-general-x4v3.pth --mix realesr-general-wdn-x4v3.pth \
      --strength 0.5 -o models/realesr-general-x4v3
"""

from __future__ import annotations

import argparse
import collections
import pickle
import struct
import zipfile

import numpy as np

_FP16_TAG = 0x01306B47  # ncnn: trọng số lưu dạng float16

_DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
}


class _Storage:
    def __init__(self, dtype):
        self.dtype = dtype


def _rebuild_tensor_v2(storage, offset, size, stride, *args):
    if len(size) == 0:
        return np.array(storage[offset])
    item = storage.itemsize
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)
    )
    return np.array(view)


def _rebuild_parameter(data, *args):
    return data


def load_pth(path: str) -> dict:
    """Đọc state_dict từ .pth (zip) mà không cần torch."""
    zf = zipfile.ZipFile(path)
    pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
    prefix = pkl[: -len("data.pkl")]

    class _Unpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if mod == "torch._utils" and name == "_rebuild_parameter":
                return _rebuild_parameter
            if mod == "torch" and name in _DTYPES:
                return _Storage(_DTYPES[name])
            raise pickle.UnpicklingError(f"không cho phép {mod}.{name} trong file .pth")

        def persistent_load(self, pid):
            _kind, stype, key, _location, _numel = pid
            raw = zf.read(f"{prefix}data/{key}")
            return np.frombuffer(raw, dtype=stype.dtype)

    obj = _Unpickler(zf.open(pkl)).load()
    for key in ("params_ema", "params"):
        if isinstance(obj, dict) and key in obj:
            return obj[key]
    return obj


def srvgg_layers(sd: dict):
    """Trả về danh sách (kind, arrays) theo thứ tự body.N."""
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("body.")})
    layers = []
    for i in idx:
        w = np.asarray(sd[f"body.{i}.weight"], np.float32)
        if w.ndim == 4:
            layers.append(("conv", w, np.asarray(sd[f"body.{i}.bias"], np.float32)))
        elif w.ndim == 1:
            layers.append(("prelu", w))
        else:
            raise ValueError(f"lớp body.{i} không đúng kiến trúc SRVGGNetCompact")
    if layers[0][0] != "conv" or layers[-1][0] != "conv":
        raise ValueError("kiến trúc không khớp SRVGGNetCompact")
    return layers


def write_ncnn(layers, upscale: int, out_prefix: str) -> None:
    lines = []
    blobs = 0

    def blob():
        nonlocal blobs
        blobs += 1
        return f"b{blobs}"

    lines.append("Input data 0 1 data")
    lines.append("Split split_in 1 2 data data_skip data_main")
    blobs += 3
    cur = "data_main"
    bin_parts: list[bytes] = []
    for n, layer in enumerate(layers):
        if layer[0] == "conv":
            _, w, b = layer
            out_c, in_c, kh, kw = w.shape
            nxt = blob()
            lines.append(
                f"Convolution conv_{n} 1 1 {cur} {nxt} 0={out_c} 1={kw} 11={kh} 4=1 5=1 6={w.size}"
            )
            bin_parts.append(struct.pack("<I", _FP16_TAG) + w.astype(np.float16).tobytes())
            bin_parts.append(b.astype("<f4").tobytes())
        else:
            _, slope = layer
            nxt = blob()
            lines.append(f"PReLU prelu_{n} 1 1 {cur} {nxt} 0={slope.size}")
            bin_parts.append(slope.astype("<f4").tobytes())
        cur = nxt
    last_c = layers[-1][1].shape[0]
    if last_c != 3 * upscale * upscale:
        raise ValueError(f"lớp cuối có {last_c} kênh, không khớp phóng x{upscale}")
    ps = blob()
    lines.append(f"PixelShuffle pixelshuffle 1 1 {cur} {ps} 0={upscale}")
    up = blob()
    lines.append(f"Interp upsample 1 1 data_skip {up} 0=1 1={float(upscale):e} 2={float(upscale):e}")
    lines.append(f"BinaryOp add 2 1 {ps} {up} output")
    blobs += 1
    header = ["7767517", f"{len(lines)} {blobs}"]
    with open(out_prefix + ".param", "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(header + lines) + "\n")
    with open(out_prefix + ".bin", "wb") as f:
        for part in bin_parts:
            f.write(part)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pth", help="file .pth SRVGGNetCompact")
    ap.add_argument("--mix", help="file .pth thứ hai để trộn trọng số (vd. bản wdn)")
    ap.add_argument("--strength", type=float, default=0.5,
                    help="tỉ lệ của file thứ nhất khi trộn (denoise strength của Real-ESRGAN)")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("-o", "--out", required=True, help="tiền tố file ra, vd models/realesr-general-x4v3")
    args = ap.parse_args()
    sd = load_pth(args.pth)
    if args.mix:
        sd2 = load_pth(args.mix)
        s = float(args.strength)
        sd = {k: s * np.asarray(v, np.float32) + (1 - s) * np.asarray(sd2[k], np.float32) for k, v in sd.items()}
    write_ncnn(srvgg_layers(sd), args.scale, args.out)
    print(f"Đã ghi {args.out}.param và {args.out}.bin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
