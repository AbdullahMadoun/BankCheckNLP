"""Overlay courtesy + legal amount boxes on check images.

Usage: python3 flash31_overlay.py results.json [out_dir]
Reads {file: {courtesy_amount:{box_px,text}, legal_amount:{box_px,text}, size:[W,H]}}
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

results_path = sys.argv[1] if len(sys.argv) > 1 else 'flash31_results.json'
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else 'flash31_overlays')
out_dir.mkdir(exist_ok=True)

results = json.loads(Path(results_path).read_text())

# Try a few common font paths so labels don't fall back to bitmap font.
def load_font(size):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()

COLORS = {
    'courtesy_amount': (255, 0, 0),     # red
    'legal_amount':    (0, 140, 255),   # blue
}

for fname, d in results.items():
    img = Image.open(f'CheckImages/{fname}.tif').convert('RGB')
    W, H = img.size
    draw = ImageDraw.Draw(img)
    font = load_font(max(14, H // 28))

    for region, color in COLORS.items():
        if region not in d:
            continue
        box = d[region]['box_px']
        text = d[region].get('text', '')
        x1, y1, x2, y2 = box
        for w in range(4):
            draw.rectangle([x1 - w, y1 - w, x2 + w, y2 + w], outline=color)
        label = f"{region}: {text}"
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        ly = max(0, y1 - th - 4)
        draw.rectangle([x1, ly, x1 + tw + 6, ly + th + 4], fill=color)
        draw.text((x1 + 3, ly + 2), label, fill=(255, 255, 255), font=font)

    out = out_dir / f"{fname}_flash31.png"
    img.save(out)
    print(f"-> {out}")
