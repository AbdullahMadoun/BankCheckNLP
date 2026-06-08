"""Courtesy-amount crop dataset for CNN-BiLSTM-CTC training."""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from .vocab import encode

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "dataset" / "patches" / "manifest.json"

IMG_HEIGHT = 48          # fixed input height
IMG_MAX_WIDTH = 320      # pad/clip width
MEAN, STD = 0.5, 0.5     # grayscale normalization


_KEEP = set("0123456789.")


def _label_for(entry: dict) -> str:
    """Reconstruct the digit-with-decimal label from a manifest entry.

    Train/val carry `raw` (e.g. "6242.60"). Test only has `digits` (digits-only
    list) — return the digit string with no decimal.

    Strips any annotator-typed characters that don't belong in a Saudi check
    courtesy amount (e.g. a stray ',') — those are data-entry noise, not
    visually present in the image.
    """
    if "raw" in entry:
        return "".join(c for c in entry["raw"] if c in _KEEP)
    return "".join(str(d) for d in entry["digits"])


def _load_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("L")
    w, h = img.size
    new_w = max(1, int(round(w * IMG_HEIGHT / h)))
    img = img.resize((new_w, IMG_HEIGHT), Image.BILINEAR)
    if new_w > IMG_MAX_WIDTH:
        img = img.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))
    return img


def _to_tensor(img: Image.Image) -> torch.Tensor:
    t = torch.from_numpy(_pil_to_array(img)).float().div_(255.0)
    t = (t - MEAN) / STD
    return t.unsqueeze(0)         # (1, H, W)


def _pil_to_array(img: Image.Image):
    import numpy as np
    return np.array(img, dtype="uint8")     # copy → writable


class CourtesyDataset(Dataset):
    """Loads courtesy crops and CTC targets.

    Either pass a built-in `split` ("train"/"val"/"test") OR a `names` list to
    pull arbitrary entries from the manifest's train+val pool (used for k-fold).

    Each item: (image: (1,H,W) float, target: 1-D LongTensor of class ids,
                target_len: int, name: str, gold_str: str)
    """

    def __init__(self, split: str | None = None, *,
                 names: Sequence[str] | None = None, augment: bool = False):
        manifest = json.loads(MANIFEST.read_text())
        if names is not None:
            pool = manifest["courtesy"]["train"] + manifest["courtesy"]["val"]
            by_name = {e["name"]: e for e in pool}
            missing = [n for n in names if n not in by_name]
            if missing:
                raise ValueError(f"{len(missing)} names not in train+val pool, e.g. {missing[:3]}")
            self.entries: Sequence[dict] = [by_name[n] for n in names]
        else:
            assert split in ("train", "val", "test")
            self.entries = manifest["courtesy"][split]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int):
        e = self.entries[i]
        img = _load_image(ROOT / e["patch"])
        if self.augment:
            img = _augment(img)
        x = _to_tensor(img)
        gold = _label_for(e)
        target = torch.tensor(encode(gold), dtype=torch.long)
        return x, target, len(target), e["name"], gold


def _augment(img: Image.Image) -> Image.Image:
    """Light photometric + geometric augmentation for handwritten crops."""
    import numpy as np
    arr = _pil_to_array(img).astype("float32")
    # brightness/contrast jitter
    arr = arr * random.uniform(0.85, 1.15) + random.uniform(-15, 15)
    arr = arr.clip(0, 255).astype("uint8")
    out = Image.fromarray(arr)
    # tiny rotation
    if random.random() < 0.5:
        out = out.rotate(random.uniform(-2.5, 2.5), resample=Image.BILINEAR, fillcolor=255)
    return out


def collate(batch):
    """Pad images to the max width in the batch; flatten targets for CTC."""
    xs, targets, target_lens, names, golds = zip(*batch)
    H = xs[0].shape[1]
    W = max(x.shape[2] for x in xs)
    out = torch.full((len(xs), 1, H, W), (0.0 - MEAN) / STD, dtype=torch.float32)
    for i, x in enumerate(xs):
        out[i, :, :, : x.shape[2]] = x
    flat_targets = torch.cat(targets) if targets else torch.zeros(0, dtype=torch.long)
    target_lens_t = torch.tensor(target_lens, dtype=torch.long)
    widths_t = torch.tensor([x.shape[2] for x in xs], dtype=torch.long)
    return out, flat_targets, target_lens_t, widths_t, list(names), list(golds)
