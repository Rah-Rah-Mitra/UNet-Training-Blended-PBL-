"""Draw demo/site/og-image.jpg, the 1200x627 link preview (Open Graph / Twitter card) of the web demo.

The right half is a real x8 result: the monarch sample through demo/weights/unetsr_x8.pt, next to the same crop of
the input with its pixels enlarged. Run from anywhere: python demo/og_image.py
Needs the weights (see README.md), torch, Pillow, numpy, matplotlib, and ideally the Inter font (falls back to DejaVu).
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from Unet.Umodel import UNet8  # noqa: E402

W, H, SPLIT = 1200, 627, 520  # canvas; the text panel is x < SPLIT, the picture x >= SPLIT
BG, FG, MUTED, ACCENT = "#0c0a09", "#f5f5f4", "#a8a29e", "#60a5fa"  # the page's dark-theme colours
CROP_X, CROP_Y = 660, 290  # top-left of the crop in the 2048x1368 x8 output: the wing and the body


def font(name, size):
    for path in (f"/usr/share/fonts/opentype/inter/{name}.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def upscale_x8(img):
    net = UNet8(3, 3)
    net.load_state_dict(torch.load(HERE / "weights" / "unetsr_x8.pt", map_location="cpu", weights_only=True))
    w, h = img.size
    lr = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255)[None]
    lr = F.pad(lr, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")  # same recipe as server.py
    with torch.inference_mode():
        sr = net.eval()(lr)[..., : h * 8, : w * 8].clamp(0, 1)
    return Image.fromarray(sr[0].mul(255).round().byte().permute(1, 2, 0).numpy())


def label(draw, xy, text, anchor):
    f = font("Inter-SemiBold", 20)
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=f, anchor=anchor)
    draw.rounded_rectangle((x0 - 12, y0 - 8, x1 + 12, y1 + 8), radius=8, fill=(12, 10, 9, 200))
    draw.text(xy, text, font=f, fill=FG, anchor=anchor)


def main():
    lr = Image.open(HERE / "site" / "samples" / "monarch.png").convert("RGB")
    sr = upscale_x8(lr)
    box = (CROP_X, CROP_Y, CROP_X + W - SPLIT, CROP_Y + H)
    before = lr.resize(sr.size, Image.NEAREST).crop(box)
    after = sr.crop(box)

    img = Image.new("RGB", (W, H), BG)
    half = (W - SPLIT) // 2
    img.paste(before.crop((0, 0, half, H)), (SPLIT, 0))
    img.paste(after.crop((half, 0, W - SPLIT, H)), (SPLIT + half, 0))

    d = ImageDraw.Draw(img, "RGBA")
    mid = SPLIT + half
    d.rectangle((mid - 2, 0, mid + 1, H), fill=FG)  # the before/after divider with a slider handle
    d.ellipse((mid - 22, H // 2 - 22, mid + 22, H // 2 + 22), fill=FG)
    d.polygon([(mid - 12, H // 2), (mid - 4, H // 2 - 8), (mid - 4, H // 2 + 8)], fill=BG)
    d.polygon([(mid + 12, H // 2), (mid + 4, H // 2 - 8), (mid + 4, H // 2 + 8)], fill=BG)
    label(d, (SPLIT + 24, 28), "Input", "la")
    label(d, (W - 24, 28), "UNetSR ×8", "ra")

    x = 56
    d.text((x, 64), "SUPER-RESOLUTION DEMO", font=font("Inter-SemiBold", 20), fill=ACCENT)
    title = font("InterDisplay-Bold", 84)
    d.text((x, 100), "UNetSR", font=title, fill=FG)
    d.text((x, 196), "upscaler", font=title, fill=FG)
    body = font("Inter-Regular", 27)
    for i, line in enumerate(["Upload a small image and get", "it back 2, 4 or 8 times larger,", "sharpened by a U-Net."]):
        d.text((x, 322 + i * 38), line, font=body, fill=MUTED)
    chip = font("Inter-SemiBold", 24)
    cx = x
    for s in ("×2", "×4", "×8"):
        x0, y0, x1, y1 = d.textbbox((cx + 16, 466), s, font=chip)
        d.rounded_rectangle((cx, 456, x1 + 16, y1 + 10), radius=10, outline=ACCENT, width=2)
        d.text((cx + 16, 466), s, font=chip, fill=ACCENT)
        cx = x1 + 30
    d.text((x, 560), "unetsr-upscaler.vercel.app", font=font("Inter-Medium", 23), fill=FG)

    out = HERE / "site" / "og-image.jpg"  # JPEG: WhatsApp skips previews over about 300 KB
    img.save(out, quality=90, optimize=True, progressive=True)
    print(out, img.size, f"{out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
