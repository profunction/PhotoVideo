"""把用户图片缩放到适合模型的大小，保持原比例。由 mflux 的 Python 环境运行（自带 Pillow）。

用法: prepare_image.py 输入 输出.png 边长   →  输出一行 “宽x高”
"""
import math
import sys

from PIL import Image, ImageOps


def fit(w, h, side):
    """面积约为 side²，宽高都是 16 的倍数，长宽比最多 2.5:1。"""
    ratio = min(2.5, max(0.4, w / h))
    tw, th = side * math.sqrt(ratio), side / math.sqrt(ratio)
    return round(tw / 16) * 16, round(th / 16) * 16


if __name__ == "__main__":
    src, dst, side = sys.argv[1], sys.argv[2], int(sys.argv[3])
    im = ImageOps.exif_transpose(Image.open(src))
    if im.has_transparency_data:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    im = im.convert("RGB")
    size = fit(*im.size, side)
    ImageOps.fit(im, size, Image.Resampling.LANCZOS).save(dst)
    print("%dx%d" % size)
