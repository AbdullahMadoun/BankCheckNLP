"""Synthetic Arabic legal-amount renderer.

Generates rendered crops on demand from real raw_text labels. Used to expand
the effective training set so the CRNN can't collapse onto the most common
template ("فقط ألف ريال لا غير") and is forced to actually attend to image
features.

Sampling protocol:
    - Pull random raw_text from the manifest's train pool.
    - Render with one of N font/size combos.
    - Apply jitter (rotation, brightness, contrast, ink darkness, blur).

The output looks NOTHING like real handwriting — that's intentional. The
purpose is text-to-image grounding, not domain matching. Real handwritten
crops carry the domain signal; synth carries the text-variation signal.
"""
from __future__ import annotations
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

import arabic_reshaper
from bidi.algorithm import get_display

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Default fallback font (always shipped with the project).
_DEFAULT_FONTS = ["Amiri-Regular.ttf"]
# System fonts to use opportunistically if available (macOS, Linux variants).
_OPPORTUNISTIC_FONTS = [
    "/System/Library/Fonts/GeezaPro.ttc",
    "/System/Library/Fonts/SFArabic.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
]


def _available_fonts() -> list[str]:
    out = []
    for f in _DEFAULT_FONTS:
        p = FONT_DIR / f
        if p.exists():
            out.append(str(p))
    for f in _OPPORTUNISTIC_FONTS:
        if Path(f).exists():
            out.append(f)
    if not out:
        raise RuntimeError(f"No Arabic-capable font found (looked in {FONT_DIR} + system)")
    return out


def render(text: str, *, font_path: str, size: int = 48,
           pad: int = 16, ink: int = 0, jitter: bool = True) -> Image.Image:
    """Render `text` to a grayscale PIL image. White background, black ink."""
    reshaped = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped)
    font = ImageFont.truetype(font_path, size)
    bbox = font.getbbox(bidi_text)
    w = bbox[2] - bbox[0] + 2 * pad
    h = bbox[3] - bbox[1] + 2 * pad
    img = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(img)
    draw.text((pad - bbox[0], pad - bbox[1]), bidi_text, font=font, fill=ink)
    if jitter:
        if random.random() < 0.5:
            img = img.rotate(random.uniform(-1.5, 1.5), resample=Image.BILINEAR, fillcolor=255)
        if random.random() < 0.4:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))
    return img


def random_render(text: str, fonts: list[str] | None = None) -> Image.Image:
    """Pick a random font + size + ink darkness, render, return PIL image."""
    fonts = fonts or _available_fonts()
    fp = random.choice(fonts)
    sz = random.randint(36, 64)
    ink = random.randint(0, 60)              # not pure black — handwriting variation
    return render(text, font_path=fp, size=sz, ink=ink, jitter=True)


def labels_from_manifest(manifest_path: Path | None = None) -> list[str]:
    """Read all train+val raw_text strings (deduped) for sampling."""
    manifest_path = manifest_path or (ROOT / "dataset" / "patches" / "manifest.json")
    m = json.loads(manifest_path.read_text())
    texts = []
    for split in ("train", "val"):
        for e in m["legal"][split]:
            rt = e.get("raw_text")
            if rt:
                texts.append(rt)
    # dedupe but keep order so seeded runs are reproducible
    seen = set(); out = []
    for t in texts:
        if t not in seen:
            seen.add(t); out.append(t)
    return out
