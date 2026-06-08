"""Legal-amount crop dataset for token-level CTC training.

Same image pipeline as `partc.dataset` (height 64, max width 768,
brightness/rotation jitter, optional synthetic renderings) but emits
TOKEN-id targets instead of char-id targets.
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


class LegalTokenDataset(Dataset):
    """Token-level twin of `partc.dataset.LegalDataset`."""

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
            kept, dropped_no_text, dropped_empty_tokens = [], 0, 0
            for e in entries:
                rt = e.get("raw_text")
                if not rt:
                    dropped_no_text += 1
                    continue
                ids = encode(rt, strict=False)
                if not ids:
                    dropped_empty_tokens += 1
                    continue
                kept.append(e)
            self.entries = kept
            if dropped_no_text or dropped_empty_tokens:
                print(f"[LegalTokenDataset {split}] kept {len(kept)}/{len(entries)} "
                      f"(no_raw_text={dropped_no_text}, empty_after_token_encode={dropped_empty_tokens})")
        self.augment = augment
        self.n_synth = n_synth
        self._synth_labels: list[str] | None = None
        self._synth_fonts: list[str] | None = None
        if n_synth > 0:
            from partc.synth import _available_fonts
            train_pool = manifest["legal"]["train"]
            self._synth_labels = sorted({
                e["raw_text"] for e in train_pool
                if e.get("raw_text") and encode(e["raw_text"], strict=False)
            })
            self._synth_fonts = _available_fonts()
            print(f"[LegalTokenDataset] synth on: real={len(self.entries)} "
                  f"synth/epoch={n_synth} from {len(self._synth_labels)} labels, "
                  f"{len(self._synth_fonts)} fonts")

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
        target = torch.tensor(encode(gold, strict=False), dtype=torch.long)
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
        target = torch.tensor(encode(gold, strict=False), dtype=torch.long)
        return x, target, len(target), "synth", gold


def collate(batch):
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
