"""Kiểm thử tách nền trên design giả lập có đáp án.

Chạy:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from design_tool.bgremove import Options, process  # noqa: E402
from synth import render, to_rgba  # noqa: E402


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def stray_pixels(alpha_out: np.ndarray, gt_alpha: np.ndarray, margin: int = 2) -> int:
    """Số pixel có alpha > 0.1 nằm ngoài nội dung thật quá `margin` px
    (bóng đổ, quầng nền, mảnh vụn bị giữ lại)."""
    near = cv2.dilate((gt_alpha > 0.02).astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
    return int(((alpha_out > 0.1) & ~near).sum())


def edge_error_on_black(out: np.ndarray, gt_alpha: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Sai số trung bình (0-255) ở dải mép khi đặt lên nền đen.

    Pixel mép còn lẫn nền trắng sẽ sáng hơn đáp án -> sai số lớn.
    """
    a = out[..., 3].astype(np.float32) / 255.0
    comp_out = out[..., :3].astype(np.float32) * a[..., None]
    comp_gt = gt_rgb * gt_alpha[..., None]
    hard = (gt_alpha > 0.5).astype(np.uint8)
    edge = (cv2.dilate(hard, np.ones((3, 3), np.uint8)) - cv2.erode(hard, np.ones((3, 3), np.uint8))) > 0
    return float(np.abs(comp_out - comp_gt).max(axis=2)[edge].mean())


class CutoutTests(unittest.TestCase):
    def check_cutout(self, max_stray=15, max_edge=30.0, **kw):
        rgb, gt_a, gt_rgb, info = render(**kw)
        res = process(to_rgba(rgb), Options(mode="cutout"))
        out = res.rgba
        a = out[..., 3].astype(np.float32) / 255.0
        self.assertGreaterEqual(iou(a >= 0.5, gt_a >= 0.5), 0.97, res.report)
        self.assertLessEqual(stray_pixels(a, gt_a), max_stray, res.report)
        self.assertLessEqual(edge_error_on_black(out, gt_a, gt_rgb), max_edge, res.report)
        # khối nhạt có vân: phần lõi (cách mép > 1.5 px) phải giữ gần đủ
        foam = cv2.erode((info["foam"] >= 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.assertGreaterEqual(float((a[foam] >= 0.5).mean()), 0.98, "khối nhạt có vân bị ăn mất")
        return res

    def test_plain_with_shadow(self):
        self.check_cutout(sticker=False, shadow=True)

    def test_plain_without_shadow(self):
        self.check_cutout(sticker=False, shadow=False)

    def test_sticker_input_cutout_removes_border(self):
        res = self.check_cutout(sticker=True, border=14, shadow=True)
        self.assertEqual(res.report["mode"], "cutout")

    def test_noisy(self):
        self.check_cutout(sticker=False, shadow=True, noise=2.5, seed=3)

    def test_jpeg_without_shadow(self):
        self.check_cutout(sticker=False, shadow=False, noise=2.5, jpeg=88, seed=3)

    def test_jpeg_with_shadow(self):
        # ảnh JPEG làm bóng đổ lốm đốm màu: chấp nhận sót vài chục pixel sát mép
        self.check_cutout(max_stray=40, max_edge=33.0, sticker=False, shadow=True, noise=2.5, jpeg=88, seed=3)


class StickerTests(unittest.TestCase):
    def test_detects_sticker_and_border_width(self):
        for border in (10, 16, 24):
            rgb, gt_a, _, _ = render(sticker=True, border=border, seed=border)
            res = process(to_rgba(rgb), Options())
            st = res.report["sticker"]
            self.assertTrue(st["is_sticker"], st)
            self.assertLessEqual(abs(st["border_px"] - border), 2.5, st)
            self.assertEqual(res.report["mode"], "sticker")

    def test_non_sticker_not_detected(self):
        for shadow in (True, False):
            rgb, _, _, _ = render(sticker=False, shadow=shadow)
            res = process(to_rgba(rgb), Options())
            self.assertFalse(res.report["sticker"]["is_sticker"], res.report["sticker"])
            self.assertEqual(res.report["mode"], "cutout")

    def test_sticker_output_is_clean(self):
        border = 14
        rgb, gt_a, _, info = render(sticker=True, border=border)
        res = process(to_rgba(rgb), Options())
        self.assertEqual(res.report["mode"], "sticker", res.report["sticker"])
        pad = res.report["pad_px"]
        a = res.rgba[..., 3].astype(np.float32) / 255.0
        a = a[pad:-pad, pad:-pad]
        rgb_out = res.rgba[pad:-pad, pad:-pad, :3]
        # Viền mới: trắng tinh, không còn nét xám cũ / bóng đổ
        sk = (info["sticker_mask"] >= 0.5).astype(np.uint8)
        hard = (gt_a > 0.02).astype(np.uint8)
        dist = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 5)
        inner = cv2.erode(sk, np.ones((7, 7), np.uint8)) > 0
        ring = inner & (dist > 3)
        self.assertGreaterEqual(float((a[ring] > 0.99).mean()), 0.99)
        self.assertGreaterEqual(float(rgb_out[ring].min()), 250)
        # Ngoài miếng sticker gốc (cách > 3 px): trong suốt. Cho phép <= 1% diện
        # tích (khe lõm sát ngưỡng có thể được lấp khi viền đo lệch 1 px)
        outside = ~(cv2.dilate(sk, np.ones((7, 7), np.uint8)) > 0)
        self.assertLessEqual(int((a[outside] > 0.02).sum()), int(0.01 * sk.sum()))
        # không còn bóng xám / nét cắt cũ: mọi pixel có alpha của viền đều trắng
        rim = (a > 0.02) & (dist > 3)
        self.assertGreaterEqual(float(rgb_out[rim].min()), 245)

    def test_forced_border_on_plain(self):
        rgb, _, _, _ = render(sticker=False)
        res = process(to_rgba(rgb), Options(mode="sticker", border_px=12))
        self.assertEqual(res.report["mode"], "sticker")
        self.assertEqual(res.report["sticker"]["output_border_px"], 12)


class OtherInputs(unittest.TestCase):
    def test_transparent_input_cleanup(self):
        rgb, gt_a, _, _ = render(sticker=False, shadow=False)
        rgba = np.dstack([rgb, (gt_a * 255).astype(np.uint8)])
        # thêm một quầng mờ xa nội dung + mảnh vụn
        dist = cv2.distanceTransform((gt_a < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        halo = (dist > 3) & (dist < 6)
        rgba[halo, 3] = 60
        rgba[5:7, 5:7, 3] = 255
        res = process(rgba, Options())
        a = res.rgba[..., 3]
        self.assertEqual(res.report["path"], "transparent-input")
        self.assertEqual(int((a[halo] > 0).sum()), 0)
        self.assertEqual(int(a[5:7, 5:7].max()), 0)

    def test_colored_background(self):
        rgb, gt_a, _, _ = render(sticker=False, shadow=False, bg=(40, 160, 90))
        res = process(to_rgba(rgb), Options(mode="cutout"))
        a = res.rgba[..., 3].astype(np.float32) / 255.0
        self.assertGreaterEqual(iou(a >= 0.5, gt_a >= 0.5), 0.97)

    def test_needs_ai_for_busy_background(self):
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError):
            process(to_rgba(rgb), Options(ai="off"))


class CliTests(unittest.TestCase):
    def test_batch_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "vào"
            src.mkdir()
            for i, st in enumerate((True, False)):
                rgb, _, _, _ = render(sticker=st, seed=i, size=320)
                cv2.imwrite(str(src / f"design_{i}.png"), rgb[..., ::-1])
            out = tmp / "ra"
            cmd = [sys.executable, str(ROOT / "tach_nen.py"), str(src), "-o", str(out), "--preview", "--ai", "off"]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            rep = json.loads((out / "bao-cao.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rep), 2)
            self.assertTrue((out / "design_0.png").is_file())
            self.assertTrue((out / "design_0_xem-truoc.jpg").is_file())
            from PIL import Image

            with Image.open(out / "design_0.png") as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertAlmostEqual(im.info["dpi"][0], 300, delta=1)


if __name__ == "__main__":
    unittest.main()
