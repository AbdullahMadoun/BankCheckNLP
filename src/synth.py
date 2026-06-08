"""Synthetic Arabic legal-amount renderer for bank check amounts.

Generates rendered image crops on demand from raw text labels. This is used
to expand the effective training set, ensuring the Convolutional Recurrent Neural
Network (CRNN) focuses on actual image features rather than collapsing onto
the most common templates (e.g., "فقط ألف ريال لا غير").

Sampling protocol:
    - Pull a random raw text label from the training pool in the manifest.
    - Render the text using a randomly selected font and font size.
    - Apply augmentations (rotation, Gaussian blur) and adjust ink darkness.

The generated images do not aim to look like real handwriting. The primary goal
is text-to-image grounding to capture text-variation signals, while real handwriting
captures the domain signals.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Base directory assumptions based on project structure
ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Default fallback fonts that are expected to be shipped with the project.
_DEFAULT_FONTS = ["Amiri-Regular.ttf"]

# System fonts to opportunistically use if available on the current OS (macOS/Linux).
_OPPORTUNISTIC_FONTS = [
    "/System/Library/Fonts/GeezaPro.ttc",
    "/System/Library/Fonts/SFArabic.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
]


def get_available_fonts() -> list[str]:
    """Discover available Arabic-capable fonts.

    Checks the local `fonts` directory for default project fonts and the OS system
    directories for opportunistic fonts.
    
    Returns:
        list[str]: A list of absolute paths to available TrueType/OpenType fonts.
        
    Raises:
        RuntimeError: If no suitable font could be found on the system.
    """
    available_fonts = []
    
    # Check default fonts included in the project
    for font_name in _DEFAULT_FONTS:
        font_path = FONT_DIR / font_name
        if font_path.exists():
            available_fonts.append(str(font_path))
            
    # Check opportunistic system fonts
    for font_path_str in _OPPORTUNISTIC_FONTS:
        font_path = Path(font_path_str)
        if font_path.exists():
            available_fonts.append(str(font_path))
            
    if not available_fonts:
        raise RuntimeError(
            f"No Arabic-capable font found (searched in {FONT_DIR} and standard system locations)."
        )
        
    return available_fonts


def render(
    text: str, 
    *, 
    font_path: str, 
    size: int = 48,
    pad: int = 16, 
    ink: int = 0, 
    jitter: bool = True
) -> Image.Image:
    """Render Arabic text to a grayscale PIL image with a white background.
    
    Handles proper Arabic letter reshaping and bidirectional (Right-To-Left) rendering.
    
    Args:
        text (str): The Arabic text to render.
        font_path (str): The file path to the TrueType/OpenType font.
        size (int, optional): The font size. Defaults to 48.
        pad (int, optional): Padding around the rendered text in pixels. Defaults to 16.
        ink (int, optional): Ink color intensity (0 for pure black, 255 for pure white).
            Defaults to 0.
        jitter (bool, optional): Whether to apply minor data augmentation (rotation
            and blur) to the image. Defaults to True.
            
    Returns:
        Image.Image: The rendered grayscale image crop containing the Arabic text.
    """
    # Reshape characters depending on their position (initial, medial, final, isolated)
    reshaped_text = arabic_reshaper.reshape(text)
    
    # Reverse string to handle Right-To-Left direction
    bidi_text = get_display(reshaped_text)
    
    # Load font and calculate text bounding box
    font = ImageFont.truetype(font_path, size)
    bbox = font.getbbox(bidi_text)
    
    width = bbox[2] - bbox[0] + 2 * pad
    height = bbox[3] - bbox[1] + 2 * pad
    
    # Create white grayscale image and draw text
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    
    # Draw text at the correct offset to account for bounding box and padding
    text_position = (pad - bbox[0], pad - bbox[1])
    draw.text(text_position, bidi_text, font=font, fill=ink)
    
    if jitter:
        # 50% chance to apply a slight rotation (-1.5 to 1.5 degrees)
        if random.random() < 0.5:
            rotation_angle = random.uniform(-1.5, 1.5)
            image = image.rotate(rotation_angle, resample=Image.BILINEAR, fillcolor=255)
            
        # 40% chance to apply Gaussian blur (radius 0.3 to 0.8)
        if random.random() < 0.4:
            blur_radius = random.uniform(0.3, 0.8)
            image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            
    return image


def random_render(text: str, fonts: list[str] | None = None) -> Image.Image:
    """Render text into an image using randomly selected visual parameters.
    
    Randomly chooses a font, font size, and ink darkness to simulate slight
    variations in handwriting, and always applies jitter.
    
    Args:
        text (str): The Arabic text to render.
        fonts (list[str] | None, optional): A list of available font paths.
            If None, available fonts will be discovered automatically. Defaults to None.
            
    Returns:
        Image.Image: The randomly rendered image crop.
    """
    fonts = fonts or get_available_fonts()
    
    selected_font_path = random.choice(fonts)
    selected_size = random.randint(36, 64)
    # Ink is not pure black to simulate realistic handwriting variation
    selected_ink = random.randint(0, 60)
    
    return render(
        text, 
        font_path=selected_font_path, 
        size=selected_size, 
        ink=selected_ink, 
        jitter=True
    )


def labels_from_manifest(manifest_path: Path | None = None) -> list[str]:
    """Extract and deduplicate raw text labels from the dataset manifest.
    
    Collects text strings from the "train" and "val" splits for the "legal" amount
    labels. Order is preserved during deduplication to ensure reproducibility when
    using random seeds.
    
    Args:
        manifest_path (Path | None, optional): Path to the `manifest.json` file.
            If None, it defaults to `ROOT/dataset/patches/manifest.json`.
            
    Returns:
        list[str]: A list of unique Arabic text strings found in the manifest.
    """
    if manifest_path is None:
        manifest_path = ROOT / "dataset" / "patches" / "manifest.json"
        
    manifest_data = json.loads(manifest_path.read_text())
    
    texts = []
    # Collect raw text from train and validation splits
    for split in ("train", "val"):
        for entry in manifest_data.get("legal", {}).get(split, []):
            raw_text = entry.get("raw_text")
            if raw_text:
                texts.append(raw_text)
                
    # Deduplicate while preserving insertion order for deterministic seeded runs
    seen_texts = set()
    unique_texts = []
    
    for text in texts:
        if text not in seen_texts:
            seen_texts.add(text)
            unique_texts.append(text)
            
    return unique_texts
