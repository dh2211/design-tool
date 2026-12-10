"""Dòng lệnh: tách nền hàng loạt.

Ví dụ:
  python tach_nen.py anh/ -o ket-qua/                 # tự nhận sticker hay không
  python tach_nen.py anh/ -o ket-qua/ --mode cutout   # bỏ viền sticker, chỉ lấy design
  python tach_nen.py a.png -o out/ --mode sticker --border 20
  python tach_nen.py anh/ -o ket-qua/ --upscale       # tách nền rồi phóng lên file in 3000x4000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

from . import __version__
from .bgremove import Options, process
from .imageio import SUPPORTED, preview, read_rgba, write_png
from .cli_upscale import add_upscale_args, describe_device, upscale_options
from .upscale import upscale_rgba


def _color(s: str) -> tuple:
    s = s.strip().lstrip("#")
    if len(s) != 6:
        raise argparse.ArgumentTypeError("màu dạng #RRGGBB, ví dụ #ffffff")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tach_nen",
        description="Tách nền design POD/sticker, làm sạch mép, giữ/vẽ lại viền sticker.",
    )
    p.add_argument("inputs", nargs="+", help="file ảnh hoặc thư mục")
    p.add_argument("-o", "--out", default="ket-qua-tach-nen", help="thư mục ghi kết quả")
    p.add_argument("--mode", choices=["auto", "sticker", "cutout"], default="auto",
                   help="auto: tự nhận sticker; sticker: luôn có viền; cutout: chỉ lấy design, bỏ viền")
    p.add_argument("--border", type=float, default=None, help="độ dày viền sticker (px); mặc định đo từ ảnh gốc; 0 = coi như không phải sticker")
    p.add_argument("--border-color", type=_color, default=(255, 255, 255), help="màu viền, mặc định #ffffff")
    p.add_argument("--holes", choices=["keep", "remove", "ai"], default="keep",
                   help="vùng nền bị bao kín (lòng chữ O...): keep giữ, remove xóa hết, ai để AI quyết")
    p.add_argument("--ai", choices=["auto", "on", "off"], default="auto",
                   help="auto: chỉ dùng AI khi cần (nền không đồng màu, --holes ai)")
    p.add_argument("--model", default="lite", help="model AI: lite | full | đường dẫn .onnx")
    p.add_argument("--tol", type=float, default=None, help="ngưỡng giống nền 0-255 (mặc định tự tính)")
    p.add_argument("--light-tol", type=float, default=110.0, help="ngưỡng trắng/xám nhạt coi là viền/bóng")
    p.add_argument("--pad", type=int, default=None, help="nới khung ảnh (px)")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--preview", action="store_true", help="ghi thêm ảnh xem nhanh trên nền đen/đỏ/trắng")
    p.add_argument("--recursive", action="store_true", help="quét cả thư mục con")
    p.add_argument("--upscale", action="store_true",
                   help="sau khi tách nền, phóng lên file in (khổ --size, mặc định 3000x4000), "
                        "ghi vào thư mục con file-in-RỘNGxCAO")
    add_upscale_args(p, prefix="upscale-")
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
    opt = Options(
        mode=args.mode,
        bg_tol=args.tol,
        light_tol=args.light_tol,
        border_px=args.border,
        border_color=args.border_color,
        holes=args.holes,
        ai=args.ai,
        pad=args.pad,
    )

    masker = None

    def ai_predict(rgb):
        nonlocal masker
        if masker is None:
            from .ai_mask import AIMasker

            masker = AIMasker(args.model)
        return masker(rgb)

    up_opt = upscale_options(args) if args.upscale else None
    if up_opt is not None:
        W, H = up_opt.size
        print_dir = out_dir / (f"file-in-{W}x{H}" if up_opt.canvas else "design-phong-to")
        print(f"Tách nền + phóng lên file in {W}x{H}, mô hình {up_opt.model}, "
              f"chạy bằng {describe_device(up_opt)}", flush=True)
    reports = []
    failed = 0
    t_all = time.time()
    for i, f in enumerate(files, 1):
        try:
            rgba = read_rgba(f)
            res = process(rgba, opt, ai_predict=None if args.ai == "off" else ai_predict)
            target = out_dir / (f.stem + ".png")
            if target.resolve() == f.resolve():  # không ghi đè ảnh gốc
                target = out_dir / (f.stem + "_tach-nen.png")
            write_png(target, res.rgba, args.dpi)
            if args.preview:
                Image.fromarray(preview(res.rgba)).save(out_dir / (f.stem + "_xem-truoc.jpg"), quality=88)
            r = {"file": str(f), "output": str(target), **res.report}
            st = r.get("sticker", {})
            kind = f"sticker viền {st.get('output_border_px', 0):g}px" if r["mode"] == "sticker" else "cắt rời"
            print(f"[{i}/{len(files)}] {f.name}: {kind}, {r['seconds']}s", flush=True)
            if up_opt is not None:
                up = upscale_rgba(res.rgba, up_opt)
                print_target = print_dir / (f.stem + ".png")
                write_png(print_target, up.rgba, args.dpi)
                if args.preview:
                    Image.fromarray(preview(up.rgba)).save(print_dir / (f.stem + "_xem-truoc.jpg"), quality=88)
                r["upscale"] = {"output": str(print_target), **up.report}
                ds = up.report["design_size"]
                print(f"  -> file in {print_target.name}: design {ds[0]}x{ds[1]}, {up.report['seconds']}s",
                      flush=True)
                if "warning" in up.report:
                    print(f"  CHÚ Ý: {up.report['warning']}", flush=True)
        except Exception as e:  # một file lỗi không làm dừng cả lô
            failed += 1
            r = {"file": str(f), "error": str(e)}
            print(f"[{i}/{len(files)}] {f.name}: LỖI - {e}", file=sys.stderr)
        reports.append(r)
    (out_dir / "bao-cao.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Xong {len(files) - failed}/{len(files)} file trong {time.time() - t_all:.1f}s -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
