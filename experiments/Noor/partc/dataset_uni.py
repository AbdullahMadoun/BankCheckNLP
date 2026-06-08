"""Same as `partc.dataset.LegalDataset` but encoded with the unified
KHATT+legal char vocab in `partc.charset`. Required so a model
pretrained on KHATT (using the unified vocab) can be fine-tuned on
legal-amount crops without a vocab mismatch.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from .charset import encode

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "dataset" / "patches" / "manifest.json"

IMG_HEIGHT = 64
IMG_MAX_WIDTH = 768
MEAN, STD = 0.5, 0.5


def _load_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("L")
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
        out = out.rotate(random.uniform(-2.0, 2.0), resample=Image.BILINEAR, fillcolor=255)
    return out


class LegalDatasetUni(Dataset):
    def __init__(self, split: str | None = None, *,
                 names: Sequence[str] | None = None,
                 augment: bool = False,
                 n_synth: int = 0):
        manifest = json.loads(MANIFEST.read_text())
        if names is not None:
            pool = manifest["legal"]["train"] + manifest["legal"]["val"]
            by_name = {e["name"]: e for e in pool}
            self.entries = [by_name[n] for n in names if n in by_name]
        else:
            assert split in ("train", "val", "test")
            entries = manifest["legal"][split]
            self.entries = [e for e in entries if e.get("raw_text")]
            dropped = len(entries) - len(self.entries)
            if dropped:
                print(f"[LegalDatasetUni {split}] dropped {dropped}/{len(entries)} (no raw_text)")
        self.augment = augment
        self.n_synth = n_synth
        self._synth_labels: list[str] | None = None
        self._synth_fonts: list[str] | None = None
        if n_synth > 0:
            from partc.synth import _available_fonts
            train_pool = manifest["legal"]["train"]
            self._synth_labels = sorted({e["raw_text"] for e in train_pool
                                          if e.get("raw_text")})
            self._synth_fonts = _available_fonts()
            print(f"[LegalDatasetUni] synth on: real={len(self.entries)} "
                  f"synth/epoch={n_synth} from {len(self._synth_labels)} labels")

    def __len__(self) -> int:
        return len(self.entries) + self.n_synth

    def __getitem__(self, i: int):
        if i < len(self.entries):
            return self._real(i)
        return self._synth_item()

    def _real(self, i: int):
        e = self.entries[i]
        img = _load_image(ROOT / e["patch"])
        if self.augment:
            img = _augment(img)
        x = _to_tensor(img)
        gold = e["raw_text"]
        target = torch.tensor(encode(gold, strict=True), dtype=torch.long)
        return x, target, len(target), e["name"], gold

    def _synth_item(self):
        from partc.synth import random_render
        gold = random.choice(self._synth_labels)          # type: ignore[arg-type]
        pil = random_render(gold, fonts=self._synth_fonts)
        w, h = pil.size
        new_w = max(1, int(round(w * IMG_HEIGHT / h)))
        pil = pil.resize((new_w, IMG_HEIGHT), Image.BILINEAR)
        if new_w > IMG_MAX_WIDTH:
            pil = pil.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))
        if self.augment:
            pil = _augment(pil)
        x = _to_tensor(pil)
        target = torch.tensor(encode(gold, strict=True), dtype=torch.long)
        return x, target, len(target), "synth", gold
