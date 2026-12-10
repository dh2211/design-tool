"""Dòng lệnh: phóng to design lên khổ in (mặc định 3000x4000, 300 DPI, nền trong suốt).

Ví dụ:
  python phong_to.py anh/ -o ket-qua-phong-to/              # mô hình general, vị trí ngực áo
  python phong_to.py a.png --place center                   # đặt giữa khổ
  python phong_to.py a.png --size 4500x5400 --model best    # khổ khác, mô hình lớn
  python phong_to.py a.png --no-canvas                      # chỉ xuất design đã phóng
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

from . import __version__
from .imageio import SUPPORTED, preview, read_rgba, write_png
from .upscale import MODELS, UpscaleOptions, list_gpus, parse_size, pick_gpu, upscale_rgba


def _size(s: str) -> tuple[int, int]:
    try:
        return parse_size(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def add_upscale_args(p: argparse.ArgumentParser, prefix: str = "") -> None:
    """Các tuỳ chọn phóng to dùng chung cho phong_to và tach_nen --upscale."""
    model_opt = f"--{prefix}model" if prefix else "--model"
    p.add_argument("--size", type=_size, default=(3000, 4000), help="khổ in RỘNGxCAO, mặc định 3000x4000")
    p.add_argument(model_opt, dest="up_model", choices=list(MODELS), default="general",
                   help="mô hình phóng: " + "; ".join(f"{k} = {m.note}" for k, m in MODELS.items()))
    p.add_argument("--place", choices=["chest", "center", "top"], default="chest",
                   help="vị trí design trên khổ: chest = ngực áo (mặc định), center = giữa, top = sát lề trên")
    p.add_argument("--fill", type=float, default=0.90, help="design chiếm tối đa bao nhiêu phần khổ (mặc định 0.9)")
    p.add_argument("--margin", type=int, default=150, help="lề an toàn tối thiểu tới mép khổ (px), mặc định 150")
    p.add_argument("--no-canvas", action="store_true", help="chỉ xuất design đã phóng, không đặt lên khổ")
    p.add_argument("--gpu", choices=["auto", "on", "off"], default="auto",
                   help="auto: dùng GPU (Vulkan) nếu có; off: chỉ dùng CPU")
    p.add_argument("--gpu-id", type=int, default=None, help="số thứ tự GPU khi máy có nhiều GPU")
    p.add_argument("--tile", type=int, default=None, help="cạnh ô xử lý (px); giảm nếu GPU báo thiếu bộ nhớ")


def upscale_options(args: argparse.Namespace) -> UpscaleOptions:
    return UpscaleOptions(
        size=args.size,
        canvas=not args.no_canvas,
        fill=args.fill,
        margin=args.margin,
        place=args.place,
        model=args.up_model,
        gpu=args.gpu,
        gpu_id=args.gpu_id,
        tile=args.tile,
    )


def describe_device(opt: UpscaleOptions) -> str:
    try:
        gid = pick_gpu(opt.gpu, opt.gpu_id)
    except RuntimeError as e:
        return f"LỖI: {e}"
    if gid is None:
        return "CPU (không thấy GPU hỗ trợ Vulkan)" if opt.gpu == "auto" else "CPU"
    name = next((n for i, n, _ in list_gpus() if i == gid), "?")
    return f"GPU {name}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="phong_to",
        description="Phóng to design lên khổ in (mặc định 3000x4000, 300 DPI), giữ nền trong suốt, mép sắc.",
    )
    p.add_argument("inputs", nargs="+", help="file ảnh hoặc thư mục")
    p.add_argument("-o", "--out", default="ket-qua-phong-to", help="thư mục ghi kết quả")
    add_upscale_args(p)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--preview", action="store_true", help="ghi thêm ảnh xem nhanh trên nền đen/đỏ/trắng")
    p.add_argument("--recursive", action="store_true", help="quét cả thư mục con")
    p.add_argument("--version", action="version", version=__version__)
    return p


def collect(inputs: list[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            files += sorted(f for f in it if f.is_file() and f.suffix.lower() in SUPPORTED)
        elif p.is_file():
            files.append(p)
        else:
            print(f"Bỏ qua (không tồn tại): {s}", file=sys.stderr)
    return files


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    files = collect(args.inputs, args.recursive)
    if not files:
        print("Không có ảnh nào để xử lý.", file=sys.stderr)
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = upscale_options(args)
    print(f"Phóng to {len(files)} file, khổ {opt.size[0]}x{opt.size[1]}, mô hình {opt.model}, "
          f"chạy bằng {describe_device(opt)}", flush=True)
    reports = []
    failed = 0
    t_all = time.time()
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}", flush=True)
        try:
            res = upscale_rgba(read_rgba(f), opt)
            target = out_dir / (f.stem + ".png")
            if target.resolve() == f.resolve():  # không ghi đè ảnh gốc
                target = out_dir / (f.stem + "_phong-to.png")
            write_png(target, res.rgba, args.dpi)
            if args.preview:
                Image.fromarray(preview(res.rgba)).save(out_dir / (f.stem + "_xem-truoc.jpg"), quality=88)
            r = {"file": str(f), "output": str(target), **res.report}
            msg = f"  -> {target.name}: design {r['design_size'][0]}x{r['design_size'][1]}, {r['seconds']}s"
            print(msg, flush=True)
            if "warning" in r:
                print(f"  CHÚ Ý: {r['warning']}", flush=True)
        except Exception as e:  # một file lỗi không làm dừng cả lô
            failed += 1
            r = {"file": str(f), "error": str(e)}
            print(f"  LỖI - {e}", file=sys.stderr, flush=True)
        reports.append(r)
    (out_dir / "bao-cao-phong-to.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    print(f"Xong {len(files) - failed}/{len(files)} file trong {time.time() - t_all:.1f}s -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
