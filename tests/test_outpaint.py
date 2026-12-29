"""画布和遮罩：不需要 Mac、模型和网络。"""
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "app/pose"))
import outpaint  # noqa: E402


class OutpaintCanvasTest(unittest.TestCase):
    def test_plan_doubles_height_within_limits(self):
        info = outpaint.plan(400, 600)
        pw, ph = info["paste"]
        cw, ch = info["canvas"]
        self.assertEqual(cw, pw)
        self.assertEqual(pw % 8, 0)
        self.assertEqual(ph % 8, 0)
        self.assertEqual(ch % 8, 0)
        self.assertLessEqual(cw, outpaint.MAX_W)
        self.assertLessEqual(ch, outpaint.MAX_H)
        self.assertGreaterEqual(ch, ph * 2 - 8)
        self.assertGreater(ch, ph)

    def test_canvas_keeps_source_on_top_and_mask_inpaints_below(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "half.png"
            Image.new("RGB", (320, 400), (200, 40, 40)).save(src)
            canvas, mask, keep = Path(tmp) / "c.png", Path(tmp) / "m.png", Path(tmp) / "k.png"
            info = outpaint.prepare(src, canvas, mask, keep)
            pw, ph = info["paste"]
            with Image.open(canvas) as im, Image.open(mask) as m, Image.open(keep) as k:
                self.assertEqual(im.size, info["canvas"])
                self.assertEqual(m.size, im.size)
                self.assertEqual(k.size, (pw, ph))
                self.assertEqual(im.getpixel((pw // 2, 4)), (200, 40, 40))
                self.assertEqual(im.getpixel((pw // 2, ph + 8)), im.getpixel((0, ph + 8)))
                self.assertEqual(m.getpixel((pw // 2, 2)), 0)
                self.assertEqual(m.getpixel((pw // 2, im.height - 2)), 255)
                self.assertGreater(m.getpixel((pw // 2, ph - 1)), 0)

    def test_composite_restores_upper_body_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen, keep, dest = Path(tmp) / "g.png", Path(tmp) / "k.png", Path(tmp) / "o.png"
            Image.new("RGB", (64, 128), (10, 20, 200)).save(gen)
            Image.new("RGB", (64, 64), (200, 40, 40)).save(keep)
            outpaint.composite(gen, keep, dest, feather=8)
            with Image.open(dest) as out:
                self.assertEqual(out.size, (64, 128))
                self.assertEqual(out.getpixel((32, 8)), (200, 40, 40))
                self.assertEqual(out.getpixel((32, 120)), (10, 20, 200))

    def test_workflow_uses_inpaint_checkpoint(self):
        import json
        g = json.loads((REPO / "app/pose/workflows/outpaint.json").read_text())
        self.assertEqual(g["model"]["inputs"]["ckpt_name"], "sd-v1-5-inpainting.safetensors")
        self.assertEqual(g["latent"]["class_type"], "VAEEncodeForInpaint")
        self.assertEqual(g["sampler"]["inputs"]["denoise"], 1.0)


if __name__ == "__main__":
    unittest.main()
