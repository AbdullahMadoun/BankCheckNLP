"""Legal-amount crop dataset for char-level CTC training.

Two data sources:
  - real handwritten crops from `dataset/patches/legal/<split>/`
  - synthetic typeset renderings from `partc.synth` (training only)

Synthetic samples use real raw_text labels from the manifest's train pool;
they are rendered fresh every __getitem__ for unbounded variation. The
synth path's purpose is to break the language-model collapse seen in the
no-synth run (model learned the most common phrase template instead of
attending to the image).
"""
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

IMG_HEIGHT = 64                    # taller than Part B (Arabic letters + diacritics)
IMG_MAX_WIDTH = 768                # legal crops are wider than courtesy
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
    return t.unsqueeze(0)          # (1, H, W)


def _augment(img: Image.Image) -> Image.Image:
    import numpy as np
    arr = np.array(img, dtype="uint8").astype("float32")
    arr = arr * random.uniform(0.85, 1.15) + random.uniform(-15, 15)
    arr = arr.clip(0, 255).astype("uint8")
    out = Image.fromarray(arr)
    if random.random() < 0.5:
        out = out.rotate(random.uniform(-2.0, 2.0), resample=Image.BILINEAR, fillcolor=255)
    return out


class LegalDataset(Dataset):
    """Loads legal-amount crops and char-level CTC targets.

    Test split has no raw_text so it can only be used for inference, not
    metric eval. Train/val both have raw_text and produce CTC targets.

    Synthetic augmentation: pass `n_synth` > 0 (training only) to append
    that many synthetic samples drawn fresh from `partc.synth.random_render`
    each epoch. Synthetic items use raw_text drawn from the train pool.
    """

    def __init__(self, split: str | None = None, *,
                 names: Sequence[str] | None = None,
                 augment: bool = False,
                 n_synth: int = 0,
                 synth_only: bool = False):
        manifest = json.loads(MANIFEST.read_text())
        if synth_only:
            # Phase-1 of curriculum: ignore the real entries entirely; the
            # dataset is pure synth. We still need val to use real entries
            # though — synth_only is a TRAIN-only flag.
            assert split == "train", "synth_only only valid for split=train"
            assert n_synth > 0, "synth_only with n_synth=0 makes no dataset"
            self.entries = []
        elif names is not None:
            pool = manifest["legal"]["train"] + manifest["legal"]["val"]
            by_name = {e["name"]: e for e in pool}
            missing = [n for n in names if n not in by_name]
            if missing:
                raise ValueError(f"{len(missing)} names not in train+val pool")
            self.entries = [by_name[n] for n in names]
        else:
            assert split in ("train", "val", "test")
            entries = manifest["legal"][split]
            self.entries = [e for e in entries if e.get("raw_text")]
            dropped = len(entries) - len(self.entries)
            if dropped:
                print(f"[LegalDataset {split}] dropped {dropped}/{len(entries)} (no raw_text)")
        self.augment = augment
        self.n_synth = n_synth
        self._synth_labels: list[str] | None = None
        self._synth_fonts: list[str] | None = None
        if n_synth > 0:
            from .synth import _available_fonts
            train_pool = manifest["legal"]["train"]
            self._synth_labels = sorted({e["raw_text"] for e in train_pool
                                          if e.get("raw_text")})
            self._synth_fonts = _available_fonts()
            mode = "synth-only" if synth_only else "real+synth"
            print(f"[LegalDataset] {mode}: real={len(self.entries)} "
                  f"synth/epoch={n_synth} from {len(self._synth_labels)} labels, "
                  f"{len(self._synth_fonts)} fonts")

    def __len__(self) -> int:
        return len(self.entries) + self.n_synth

    def __getitem__(self, i: int):
        if i < len(self.entries):
            return self._real(i)
        return self._synth()

    def _real(self, i: int):
        e = self.entries[i]
        img = _load_image(ROOT / e["patch"])
        if self.augment:
            img = _augment(img)
        x = _to_tensor(img)
        gold = e["raw_text"]
        target = torch.tensor(encode(gold), dtype=torch.long)
        return x, target, len(target), e["name"], gold

    def _synth(self):
        from .synth import random_render
        gold = random.choice(self._synth_labels)          # type: ignore[arg-type]
        pil = random_render(gold, fonts=self._synth_fonts)
        # Resize to IMG_HEIGHT preserving aspect ratio (same as real path).
        w, h = pil.size
        new_w = max(1, int(round(w * IMG_HEIGHT / h)))
        pil = pil.resize((new_w, IMG_HEIGHT), Image.BILINEAR)
        if new_w > IMG_MAX_WIDTH:
            pil = pil.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))
        if self.augment:
            pil = _augment(pil)
        x = _to_tensor(pil)
        target = torch.tensor(encode(gold), dtype=torch.long)
        return x, target, len(target), "synth", gold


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
