"""Legal-amount crop dataset for character-level CTC training.

This module provides data loading and augmentation for the legal amount crops
from handwritten Arabic checks. It integrates two data sources:
  1. Real handwritten crops from the dataset manifest.
  2. Synthetically generated typeset renderings.

Synthetic samples are generated dynamically during training to prevent language-model
collapse, ensuring the model attends to the visual features rather than simply
memorizing common phrase templates.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .vocab import encode

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "dataset" / "patches" / "manifest.json"

IMG_HEIGHT = 64
IMG_MAX_WIDTH = 768
MEAN = 0.5
STD = 0.5


def _load_image(path: Path) -> Image.Image:
    """Loads an image from the given path and resizes it to a fixed height.

    The aspect ratio is preserved during resizing. If the resized width exceeds
    IMG_MAX_WIDTH, the image is cropped.

    Args:
        path (Path): Path to the image file.

    Returns:
        Image.Image: The resized and potentially cropped PIL Image in grayscale.
    """
    image = Image.open(path).convert("L")
    width, height = image.size
    
    new_width = max(1, int(round(width * IMG_HEIGHT / height)))
    image = image.resize((new_width, IMG_HEIGHT), Image.BILINEAR)
    
    if new_width > IMG_MAX_WIDTH:
        image = image.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))
        
    return image


def _to_tensor(image: Image.Image) -> torch.Tensor:
    """Converts a PIL Image to a normalized PyTorch tensor.

    Args:
        image (Image.Image): The input image.

    Returns:
        torch.Tensor: Normalized image tensor of shape (1, H, W).
    """
    image_array = np.array(image, dtype="uint8")
    tensor = torch.from_numpy(image_array).float().div_(255.0)
    normalized_tensor = (tensor - MEAN) / STD
    return normalized_tensor.unsqueeze(0)


def _augment(image: Image.Image) -> Image.Image:
    """Applies random brightness, contrast, and rotation augmentations.

    Args:
        image (Image.Image): The input image to augment.

    Returns:
        Image.Image: The augmented PIL Image.
    """
    image_array = np.array(image, dtype="uint8").astype("float32")
    
    # Random brightness and contrast variations
    contrast_factor = random.uniform(0.85, 1.15)
    brightness_shift = random.uniform(-15, 15)
    
    image_array = image_array * contrast_factor + brightness_shift
    image_array = image_array.clip(0, 255).astype("uint8")
    
    augmented_image = Image.fromarray(image_array)
    
    # Random rotation
    if random.random() < 0.5:
        rotation_angle = random.uniform(-2.0, 2.0)
        augmented_image = augmented_image.rotate(
            rotation_angle, resample=Image.BILINEAR, fillcolor=255
        )
        
    return augmented_image


class LegalDataset(Dataset):
    """Loads legal-amount crops and character-level CTC targets.

    The test split does not include raw_text labels, meaning it can only be used
    for inference. Train and validation splits include raw_text for CTC target generation.

    Attributes:
        entries (List[Dict[str, Any]]): The loaded metadata entries from the manifest.
        augment (bool): Whether data augmentation should be applied.
        n_synth (int): Number of synthetic samples to dynamically generate per epoch.
    """

    def __init__(
        self,
        split: Optional[str] = None,
        *,
        names: Optional[Sequence[str]] = None,
        augment: bool = False,
        n_synth: int = 0,
        synth_only: bool = False,
    ):
        """Initializes the LegalDataset.

        Args:
            split (Optional[str]): The dataset split to load ('train', 'val', 'test').
            names (Optional[Sequence[str]]): Specific entry names to load. Overrides `split`.
            augment (bool): Whether to apply data augmentation.
            n_synth (int): Number of synthetic samples to draw fresh each epoch. Only
                used during training.
            synth_only (bool): If True, ignores real entries entirely. Only valid for
                the 'train' split.

        Raises:
            ValueError: If specific names are requested but not found in the manifest.
            AssertionError: If invalid combinations of arguments are provided.
        """
        self.augment = augment
        self.n_synth = n_synth
        
        self.entries: List[Dict[str, Any]] = []
        self._synth_labels: Optional[List[str]] = None
        self._synth_fonts: Optional[List[str]] = None
        
        manifest_data = json.loads(MANIFEST.read_text())
        
        self._initialize_entries(manifest_data, split, names, synth_only)
        self._initialize_synth_data(manifest_data, n_synth, synth_only)

    def _initialize_entries(
        self,
        manifest_data: Dict[str, Any],
        split: Optional[str],
        names: Optional[Sequence[str]],
        synth_only: bool,
    ) -> None:
        """Loads and filters real data entries based on initialization parameters.

        Args:
            manifest_data (Dict[str, Any]): The loaded JSON manifest data.
            split (Optional[str]): The dataset split to load.
            names (Optional[Sequence[str]]): Specific entry names to load.
            synth_only (bool): Whether to skip loading real entries.
        """
        if synth_only:
            # Curriculum learning phase 1: ignore real entries entirely.
            assert split == "train", "The 'synth_only' flag is only valid for split='train'."
            assert self.n_synth > 0, "Using 'synth_only' requires n_synth > 0."
            self.entries = []
            return

        if names is not None:
            train_pool = manifest_data["legal"]["train"]
            val_pool = manifest_data["legal"]["val"]
            combined_pool = train_pool + val_pool
            
            entries_by_name = {entry["name"]: entry for entry in combined_pool}
            missing_names = [name for name in names if name not in entries_by_name]
            
            if missing_names:
                raise ValueError(f"{len(missing_names)} names were not found in the train+val pool.")
                
            self.entries = [entries_by_name[name] for name in names]
            return

        assert split in ("train", "val", "test"), "Split must be 'train', 'val', or 'test'."
        split_entries = manifest_data["legal"][split]
        self.entries = [entry for entry in split_entries if entry.get("raw_text")]
        
        dropped_count = len(split_entries) - len(self.entries)
        if dropped_count > 0:
            print(f"[LegalDataset {split}] Dropped {dropped_count}/{len(split_entries)} entries (no raw_text).")

    def _initialize_synth_data(
        self,
        manifest_data: Dict[str, Any],
        n_synth: int,
        synth_only: bool,
    ) -> None:
        """Initializes labels and fonts needed for synthetic data generation.

        Args:
            manifest_data (Dict[str, Any]): The loaded JSON manifest data.
            n_synth (int): Number of synthetic samples to generate per epoch.
            synth_only (bool): Whether the dataset is running in synthetic-only mode.
        """
        if n_synth <= 0:
            return

        from .synth import _available_fonts
        
        train_pool = manifest_data["legal"]["train"]
        unique_labels = {entry["raw_text"] for entry in train_pool if entry.get("raw_text")}
        
        self._synth_labels = sorted(unique_labels)
        self._synth_fonts = _available_fonts()
        
        mode = "synth-only" if synth_only else "real+synth"
        print(
            f"[LegalDataset] Mode: {mode}. Real entries: {len(self.entries)}, "
            f"Synthetic samples/epoch: {n_synth} drawn from {len(self._synth_labels)} labels "
            f"and {len(self._synth_fonts)} fonts."
        )

    def __len__(self) -> int:
        """Returns the total number of items in the dataset per epoch.

        Returns:
            int: The sum of real entries and synthetic samples.
        """
        return len(self.entries) + self.n_synth

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int, str, str]:
        """Retrieves a single dataset item.

        Args:
            index (int): The index of the item to retrieve.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, int, str, str]: A tuple containing:
                - The image tensor.
                - The target label tensor.
                - The length of the target label.
                - The name of the entry (or "synth").
                - The raw gold text.
        """
        if index < len(self.entries):
            return self._get_real_sample(index)
        return self._get_synthetic_sample()

    def _get_real_sample(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int, str, str]:
        """Retrieves and processes a real handwritten image sample.

        Args:
            index (int): The index of the real entry to retrieve.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, int, str, str]: Processed image tensor and target metadata.
        """
        entry = self.entries[index]
        image_path = ROOT / entry["patch"]
        image = _load_image(image_path)
        
        if self.augment:
            image = _augment(image)
            
        image_tensor = _to_tensor(image)
        gold_text = entry["raw_text"]
        target_tensor = torch.tensor(encode(gold_text), dtype=torch.long)
        
        return image_tensor, target_tensor, len(target_tensor), entry["name"], gold_text

    def _get_synthetic_sample(self) -> Tuple[torch.Tensor, torch.Tensor, int, str, str]:
        """Generates and processes a synthetic typeset image sample.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, int, str, str]: Processed image tensor and target metadata.
        """
        from .synth import random_render
        
        # Select a random label from the training pool
        gold_text = random.choice(self._synth_labels)  # type: ignore
        image = random_render(gold_text, fonts=self._synth_fonts)
        
        # Resize to preserve aspect ratio (matches the real path behavior)
        width, height = image.size
        new_width = max(1, int(round(width * IMG_HEIGHT / height)))
        image = image.resize((new_width, IMG_HEIGHT), Image.BILINEAR)
        
        if new_width > IMG_MAX_WIDTH:
            image = image.crop((0, 0, IMG_MAX_WIDTH, IMG_HEIGHT))
            
        if self.augment:
            image = _augment(image)
            
        image_tensor = _to_tensor(image)
        target_tensor = torch.tensor(encode(gold_text), dtype=torch.long)
        
        return image_tensor, target_tensor, len(target_tensor), "synth", gold_text


def collate(
    batch: List[Tuple[torch.Tensor, torch.Tensor, int, str, str]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]:
    """Collates a list of dataset items into a batch.

    Pads images to the maximum width in the batch and flattens target tensors
    for CTC loss computation.

    Args:
        batch (List[Tuple]): A list of dataset items from LegalDataset.__getitem__.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]:
            - Padded image batch tensor (N, 1, H, max_W).
            - Flattened target labels tensor.
            - Tensor of target lengths.
            - Tensor of image widths.
            - List of entry names.
            - List of gold texts.
    """
    images, targets, target_lengths, names, gold_texts = zip(*batch)
    
    height = images[0].shape[1]
    max_width = max(image.shape[2] for image in images)
    
    # Initialize batch tensor with normalized padding value
    padding_value = (0.0 - MEAN) / STD
    batch_images = torch.full(
        (len(images), 1, height, max_width), 
        padding_value, 
        dtype=torch.float32
    )
    
    # Copy individual images into the padded batch tensor
    for i, image in enumerate(images):
        width = image.shape[2]
        batch_images[i, :, :, :width] = image
        
    if targets:
        flattened_targets = torch.cat(targets)
    else:
        flattened_targets = torch.zeros(0, dtype=torch.long)
        
    lengths_tensor = torch.tensor(target_lengths, dtype=torch.long)
    widths_tensor = torch.tensor([image.shape[2] for image in images], dtype=torch.long)
    
    return batch_images, flattened_targets, lengths_tensor, widths_tensor, list(names), list(gold_texts)
