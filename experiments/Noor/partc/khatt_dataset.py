"""KHATT line-level dataset adapter (Teklia/KHATT_v1.0 from Hugging Face).

Resizes each line to fixed height (matching `partc.dataset.IMG_HEIGHT`)
preserving aspect ratio, encodes the text using the unified char vocab in
`partc.charset`. Used for the Part-C pretrain phase.
"""
from __future__ import annotations
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .charset import encode

IMG_HEIGHT = 64                    # match partc.dataset
IMG_MAX_WIDTH = 1024               # KHATT lines can be wide (~2200 px native)
MEAN, STD = 0.5, 0.5


def _load_image(pil_img: Image.Image) -> Image.Image:
    img = pil_img.convert("L")
    w, h = img.size
    new_w = max(1, int(round(w * IMG_HEIGHT / h)))
    img = img.resize((new_w, IMG_HEIGHT), Image.BILINEAR)
    if new_w > IMG_MAX_WIDTH:
        img = img.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))
    return img


def _to_tensor(img: Image.Image) -> torch.Tensor:
    import numpy as np
    arr = np.array(img, dtype="uint8")
    t = torch.from_numpy(arr).float().div_(255.0)
    t = (t - MEAN) / STD
    return t.unsqueeze(0)


def _augment(img: Image.Image) -> Image.Image:
    import numpy as np
    arr = np.array(img, dtype="uint8").astype("float32")
    arr = arr * random.uniform(0.85, 1.15) + random.uniform(-15, 15)
    arr = arr.clip(0, 255).astype("uint8")
    out = Image.fromarray(arr)
    if random.random() < 0.5:
        out = out.rotate(random.uniform(-1.5, 1.5), resample=Image.BILINEAR, fillcolor=255)
    return out


class KhattDataset(Dataset):
    """Wraps a HuggingFace KHATT split into the same (image, target) format
    as `partc.dataset.LegalDataset`."""

    def __init__(self, split: str = "train", *, augment: bool = False,
                 cache_dir: str | None = None,
                 hf_id: str = "Teklia/KHATT_v1.0",
                 max_samples: int | None = None):
        from datasets import load_dataset
        kwargs = {}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        ds = load_dataset(hf_id, split=split, trust_remote_code=False, **kwargs)
        # Filter rows with empty/None text
        rows = [r for r in ds if r.get("text")]
        if max_samples:
            rows = rows[:max_samples]
        self.rows = rows
        self.augment = augment
        # Pre-compute encoded targets. strict=False because rare chars (e.g.
        # the underscore that appears in 1 KHATT val sample) shouldn't crash
        # training; they get silently dropped from the target sequence.
        self.encoded = [encode(r["text"], strict=False) for r in rows]
        # Drop now-empty samples (very rare).
        keep = [(r, e) for r, e in zip(rows, self.encoded) if e]
        if len(keep) < len(rows):
            print(f"[KhattDataset {split}] dropped {len(rows)-len(keep)} samples (empty after encode)")
        self.rows = [r for r, _ in keep]
        self.encoded = [e for _, e in keep]
        print(f"[KhattDataset {split}] {len(self.rows)} samples loaded")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = _load_image(r["image"])
        if self.augment:
            img = _augment(img)
        x = _to_tensor(img)
        target = torch.tensor(self.encoded[i], dtype=torch.long)
        return x, target, len(target), f"khatt_{i}", r["text"]
