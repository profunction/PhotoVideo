"""把半身照铺到更高的画布上，并做出扩图用的遮罩。由 pose-env 的 Python 运行（自带 Pillow）。"""
from PIL import Image, ImageOps

MAX_W, MAX_H = 512, 1024  # SD 1.5 修补在 16GB Mac 上比较稳的上限
FEATHER = 32  # 原图底边留一条过渡带，避免腰线处出现硬缝


def align8(n):
    return max(8, int(round(n / 8.0) * 8))


def plan(src_w, src_h):
    """原图缩放到上半幅，画布高度约为原图的 2 倍，宽高都是 8 的倍数。"""
    if src_w < 1 or src_h < 1:
        raise ValueError("图片尺寸无效。")
    scale = min(MAX_W / src_w, (MAX_H / 2) / src_h)
    pw, ph = min(MAX_W, align8(src_w * scale)), min(MAX_H // 2, align8(src_h * scale))
    cw, ch = pw, min(MAX_H, max(ph + 8, align8(ph * 2)))
    return {"paste": (pw, ph), "canvas": (cw, ch), "feather": min(FEATHER, max(8, ph // 4)), "scale": scale}


def _open(path):
    im = ImageOps.exif_transpose(Image.open(path))
    if im.has_transparency_data:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return im.convert("RGB")


def _edge_color(im):
    band = im.crop((0, max(0, im.height - 4), im.width, im.height)).resize((1, 1), Image.Resampling.BOX)
    return band.getpixel((0, 0))


def build_mask(size, paste_h, feather):
    """黑色保留原图像素，白色表示要补画的区域；底边有一条渐变。"""
    w, h = size
    mask = Image.new("L", (w, h), 255)
    keep = max(0, paste_h - feather)
    if keep:
        mask.paste(0, (0, 0, w, keep))
    for y in range(keep, min(paste_h, h)):
        t = (y - keep + 1) / max(1, feather)
        mask.paste(int(round(255 * t)), (0, y, w, y + 1))
    return mask


def prepare(src, canvas_path, mask_path, keep_path=None):
    """写出画布、遮罩，以及缩放后的原图（生成后贴回上半身）。"""
    im = _open(src)
    info = plan(*im.size)
    pw, ph = info["paste"]
    cw, ch = info["canvas"]
    placed = im.resize((pw, ph), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (cw, ch), _edge_color(placed))
    canvas.paste(placed, (0, 0))
    mask = build_mask((cw, ch), ph, info["feather"])
    canvas.save(canvas_path)
    mask.save(mask_path)
    if keep_path:
        placed.save(keep_path)
    return info


def composite(generated_path, keep_path, dest, feather):
    """把原来的脸和上半身像素贴回去，只在底边过渡带保留模型画的衔接。"""
    gen = Image.open(generated_path).convert("RGB")
    keep = Image.open(keep_path).convert("RGB")
    if gen.size[0] != keep.size[0] or gen.size[1] < keep.size[1]:
        gen = gen.resize((keep.size[0], max(gen.size[1], keep.size[1] * 2)), Image.Resampling.LANCZOS)
    out = gen.copy()
    ph = keep.height
    solid = max(0, ph - feather)
    if solid:
        out.paste(keep.crop((0, 0, keep.width, solid)), (0, 0))
    for y in range(solid, ph):
        t = (y - solid + 1) / max(1, feather)
        row_keep = keep.crop((0, y, keep.width, y + 1))
        row_gen = gen.crop((0, y, gen.width, y + 1))
        out.paste(Image.blend(row_keep, row_gen, t), (0, y))
    out.save(dest)
    return out.size
