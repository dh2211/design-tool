"""Kiểm thử phần phóng to (upscale) lên khổ in.

Chạy:  python -m unittest discover -s tests -v

Các test đầu dùng "mô hình giả" (phóng bằng nội suy thường) để kiểm tra phần xử lý
quanh mô hình: tính kích thước, vị trí trên khổ, loang màu, mép trong suốt.
Các test cuối chạy mô hình Real-ESRGAN thật qua ncnn (bỏ qua nếu chưa cài ncnn).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from design_tool import upscale as up  # noqa: E402
from design_tool.upscale import UpscaleOptions, bleed_colors, fit_size, place_on_canvas, upscale_rgba  # noqa: E402

try:
    import ncnn  # noqa: F401

    HAVE_NCNN = True
except ImportError:
    HAVE_NCNN = False


class FakeUpscaler:
    """Thay mô hình AI bằng nội suy bicubic x4 (cùng giao diện với Upscaler)."""

    scale = 4
    device = "giả"

    def __init__(self):
        self.calls = 0

    def run(self, rgb, need=None, label="", base=None, tile=None, gray=False):
        self.calls += 1
        h, w = rgb.shape[:2]
        out = cv2.resize(rgb, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
        return out.mean(axis=2).astype(np.uint8) if gray else out


class FakeModelMixin:
    def setUp(self):
        self.fake = FakeUpscaler()
        self._orig = up.get_upscaler
        up.get_upscaler = lambda key, opt: self.fake

    def tearDown(self):
        up.get_upscaler = self._orig


def disk_rgba(size=200, r=70, color=(220, 20, 20), matte=(255, 255, 255)) -> np.ndarray:
    """Hình tròn màu có mép khử răng cưa; phần trong suốt mang màu 'matte' (như PNG xuất từ app)."""
    big = np.zeros((size * 8, size * 8), np.uint8)
    cv2.circle(big, (size * 4, size * 4), r * 8, 255, -1)
    a = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    rgb = np.empty((size, size, 3), np.uint8)
    rgb[:] = matte
    rgb[a > 0] = color
    return np.dstack([rgb, a])


class LayoutTests(unittest.TestCase):
    def test_fit_wide_design_fills_90_percent_width(self):
        self.assertEqual(fit_size(1000, 500, UpscaleOptions()), (2700, 1350))

    def test_fit_tall_design_limited_by_height(self):
        self.assertEqual(fit_size(500, 1000, UpscaleOptions()), (1800, 3600))

    def test_fit_respects_margin(self):
        w, h = fit_size(1000, 1000, UpscaleOptions(fill=1.0, margin=150))
        self.assertEqual((w, h), (2700, 2700))

    def test_place_chest_center_top(self):
        d = np.full((1350, 2700, 4), 255, np.uint8)
        for place, y in (("chest", 440), ("center", (4000 - 1350) // 2), ("top", 150)):
            canvas, pos = place_on_canvas(d, UpscaleOptions(place=place))
            self.assertEqual(canvas.shape, (4000, 3000, 4))
            self.assertEqual(pos, (150, y), place)
            self.assertEqual(int(canvas[..., 3].sum() // 255), 1350 * 2700)

    def test_place_chest_keeps_bottom_margin(self):
        d = np.full((3600, 1800, 4), 255, np.uint8)
        _, (x, y) = place_on_canvas(d, UpscaleOptions(place="chest"))
        self.assertEqual(x, 600)
        self.assertGreaterEqual(4000 - (y + 3600), 150)
        self.assertGreaterEqual(y, 150)


class BleedTests(unittest.TestCase):
    def test_bleed_keeps_design_and_fills_transparent(self):
        rgba = disk_rgba()
        out = bleed_colors(rgba[..., :3].copy(), rgba[..., 3], 16)
        known = rgba[..., 3] >= 16
        np.testing.assert_array_equal(out[known], rgba[..., :3][known])
        # gần mép, phần trong suốt phải mang màu đỏ của design, không còn trắng
        ring = (cv2.dilate(known.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~known
        self.assertGreater(out[ring][:, 0].min(), 200)
        self.assertLess(out[ring][:, 1:].max(), 60)


class PipelineFakeModelTests(FakeModelMixin, unittest.TestCase):
    def test_output_canvas_and_position(self):
        res = upscale_rgba(disk_rgba(), UpscaleOptions())
        self.assertEqual(res.rgba.shape, (4000, 3000, 4))
        x0, y0, x1, y1 = up.content_box(res.rgba[..., 3], 10)
        self.assertLessEqual(abs((x0 + x1) / 2 - 1500), 3)  # giữa theo chiều ngang
        self.assertLessEqual(abs(y0 - 440), 3)  # mép trên nội dung ở vị trí ngực áo
        self.assertLessEqual(abs((x1 - x0) - 2700), 3)  # nội dung rộng đúng 90% khổ
        self.assertEqual(res.report["canvas"], [3000, 4000])

    def test_no_white_fringe_on_dark_shirt(self):
        res = upscale_rgba(disk_rgba(matte=(255, 255, 255)), UpscaleOptions())
        a = res.rgba[..., 3]
        edge = (a > 0) & (a < 255)
        self.assertGreater(edge.sum(), 100)
        rgb = res.rgba[..., :3][edge].astype(int)
        # màu ở mép vẫn là đỏ của design, không lẫn trắng của nền ẩn
        self.assertGreater(rgb[:, 0].min(), 190)
        self.assertLess(rgb[:, 1:].max(), 70)

    def test_alpha_is_clean(self):
        res = upscale_rgba(disk_rgba(), UpscaleOptions())
        a = res.rgba[..., 3]
        self.assertFalse(((a > 0) & (a < 8)).any())
        self.assertFalse(((a > 247) & (a < 255)).any())
        self.assertTrue((res.rgba[a == 0, :3] == 0).all())

    def test_opaque_image_without_alpha(self):
        rgba = disk_rgba()
        rgba[..., 3] = 255
        res = upscale_rgba(rgba, UpscaleOptions(canvas=False))
        self.assertEqual(res.rgba.shape[:2], (2700, 2700))
        self.assertTrue((res.rgba[..., 3] == 255).all())

    def test_large_image_skips_model(self):
        rgba = cv2.resize(disk_rgba(), (4000, 4000), interpolation=cv2.INTER_NEAREST)
        res = upscale_rgba(rgba, UpscaleOptions(canvas=False))
        self.assertEqual(self.fake.calls, 0)
        self.assertIn("không dùng AI", res.report["model"])

    def test_tiny_image_warns(self):
        rgba = cv2.resize(disk_rgba(), (100, 100), interpolation=cv2.INTER_AREA)
        res = upscale_rgba(rgba, UpscaleOptions())
        self.assertIn("warning", res.report)


@unittest.skipUnless(HAVE_NCNN, "chưa cài ncnn")
class RealModelTests(unittest.TestCase):
    def test_general_model_cpu_and_tiles_have_no_seams(self):
        rng = np.random.default_rng(1)
        img = np.zeros((96, 96, 3), np.uint8)
        img[:] = (40, 90, 160)
        for _ in range(25):
            c = tuple(int(v) for v in rng.integers(0, 255, 3))
            p = tuple(int(v) for v in rng.integers(0, 96, 2))
            cv2.circle(img, p, int(rng.integers(4, 18)), c, -1, lineType=cv2.LINE_AA)
        one = up.Upscaler("general", gpu="off", tile=256).run(img)
        tiled = up.Upscaler("general", gpu="off", tile=32).run(img)
        self.assertEqual(one.shape, (384, 384, 3))
        diff = np.abs(one.astype(int) - tiled.astype(int))
        self.assertLess(diff.mean(), 0.5)
        self.assertLessEqual(diff.max(), 12)
        # AI phải sắc hơn nội suy thường (độ tương phản mép cao hơn)
        cubic = cv2.resize(img, (384, 384), interpolation=cv2.INTER_CUBIC)
        lap = lambda x: float(np.abs(cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.CV_32F)).mean())
        self.assertGreater(lap(one), lap(cubic))

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "thiet-ke.png"
            Image.fromarray(disk_rgba(size=120, r=50)).save(src)
            out = Path(tmp) / "ket qua"
            r = subprocess.run([sys.executable, str(ROOT / "phong_to.py"), str(src), "-o", str(out), "--gpu", "off"],
                               capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with Image.open(out / "thiet-ke.png") as im:
                self.assertEqual(im.size, (3000, 4000))
                self.assertEqual(im.mode, "RGBA")
                self.assertAlmostEqual(im.info["dpi"][0], 300, delta=0.5)
            self.assertTrue((out / "bao-cao-phong-to.json").exists())


if __name__ == "__main__":
    unittest.main()
