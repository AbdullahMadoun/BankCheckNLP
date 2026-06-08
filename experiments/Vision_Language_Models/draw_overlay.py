import sys
from PIL import Image, ImageDraw, ImageFont

img_path = 'CheckImages/jpg/ac00002.jpg'
out_path = 'ac00002_annotated.jpg'

img = Image.open(img_path).convert('RGB')
W, H = img.size
draw = ImageDraw.Draw(img)

def get_pixel_coords(bbox_norm):
    ymin, xmin, ymax, xmax = bbox_norm
    return [xmin * W / 1000, ymin * H / 1000, xmax * W / 1000, ymax * H / 1000]

courtesy_box = get_pixel_coords([536, 735, 638, 988])
legal_box = get_pixel_coords([549, 396, 642, 733])

courtesy_text = "١٥٠٠"
legal_text = "المبلغ فقط الف وخمسمائة ريال"

font = ImageFont.load_default()
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 32)
except Exception:
    try:
        font = ImageFont.truetype("/System/Library/Fonts/GeezaPro.ttc", 32)
    except Exception:
        pass

# Courtesy (Red)
x1, y1, x2, y2 = courtesy_box
draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
draw.text((x1, max(0, y1 - 40)), f"Courtesy: {courtesy_text}", fill="red", font=font)

# Legal (Blue)
x1, y1, x2, y2 = legal_box
draw.rectangle([x1, y1, x2, y2], outline="blue", width=4)
draw.text((x1, max(0, y1 - 40)), f"Legal: {legal_text}", fill="blue", font=font)

img.save(out_path)
print(f"Annotated image saved to {out_path}")
