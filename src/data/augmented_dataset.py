"""
Augmented Dataset Engine.
Combines real training images with accepted synthetic samples while preserving
validation and test sets completely untouched to prevent data leakage.

Training, validation and test data for the classifier all go through the same
classifier transform (ImageNet normalization); only training adds flips/jitter
when is_train=True. Use get_eval_dataloader for validation/test.
"""

import os
import sys
import pandas as pd
from typing import Optional, Tuple
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

# Ensure root path resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import DATASET_ZIP
from src.data.dataset import FacialExpressionDataset
from src.data.preprocessing import get_classifier_transforms, tensor_to_pil


class CombinedAugmentedDataset(Dataset):
    """
    Unified dataset supporting real images (zip/folder-backed, or a pre-cropped face cache)
    and disk-backed synthetic images.
    """
    def __init__(
        self,
        real_manifest_path: Optional[str] = None,
        synthetic_manifest_path: Optional[str] = None,
        zip_path: str = DATASET_ZIP,
        image_size: int = 64,
        is_train: bool = True,
        real_cache_path: Optional[str] = None
    ):
        if real_cache_path:
            from src.data.face_cache import CachedFaceDataset
            cache = CachedFaceDataset(real_cache_path)
            self.real_images = cache.images.permute(0, 2, 3, 1).numpy()  # (N, H, W, C) uint8
            self.real_labels = cache.labels
            self.real_dataset = None
            self.real_len = len(self.real_labels)
        elif real_manifest_path:
            self.real_dataset = FacialExpressionDataset(
                manifest=real_manifest_path,
                zip_path=zip_path,
                image_size=image_size
            )
            self.real_len = len(self.real_dataset)
        else:
            raise ValueError("Provide real_manifest_path or real_cache_path.")

        self.synthetic_df = None
        if synthetic_manifest_path:
            if not os.path.exists(synthetic_manifest_path):
                raise FileNotFoundError(f"Synthetic manifest not found: {synthetic_manifest_path}")
            df_syn = pd.read_csv(synthetic_manifest_path)
            if len(df_syn) == 0:
                raise ValueError(f"Synthetic manifest is empty: {synthetic_manifest_path}")
            self.synthetic_df = df_syn.reset_index(drop=True)
            base = os.path.dirname(os.path.abspath(synthetic_manifest_path))
            # Resolve relative image paths against the manifest's folder (portable manifests).
            self.synthetic_df["image_path"] = [
                p if os.path.isabs(p) else os.path.join(base, p) for p in self.synthetic_df["image_path"]
            ]

        self.transform = get_classifier_transforms(image_size=image_size, is_train=is_train)
        self.syn_len = len(self.synthetic_df) if self.synthetic_df is not None else 0

    def __len__(self) -> int:
        return self.real_len + self.syn_len

    def _real_pil(self, idx: int) -> Tuple[Image.Image, torch.Tensor]:
        if self.real_dataset is None:
            return Image.fromarray(self.real_images[idx]), self.real_labels[idx]
        img_tensor, label_tensor = self.real_dataset[idx]
        # Convert [-1, 1] tensor back to PIL then apply classifier transform
        return tensor_to_pil(img_tensor), label_tensor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < self.real_len:
            pil_img, label_tensor = self._real_pil(idx)
            return self.transform(pil_img), label_tensor
        # Load synthetic image from disk
        row = self.synthetic_df.iloc[idx - self.real_len]
        pil_img = Image.open(row["image_path"]).convert("RGB")
        return self.transform(pil_img), torch.tensor(int(row["class_id"]), dtype=torch.long)


def get_augmented_dataloader(
    real_manifest_path: Optional[str] = None,
    synthetic_manifest_path: Optional[str] = None,
    batch_size: int = 32,
    shuffle: bool = True,
    is_train: bool = True,
    real_cache_path: Optional[str] = None,
    num_workers: int = 0
) -> DataLoader:
    """Factory helper returning DataLoader for augmented training set."""
    ds = CombinedAugmentedDataset(
        real_manifest_path=real_manifest_path,
        synthetic_manifest_path=synthetic_manifest_path,
        is_train=is_train,
        real_cache_path=real_cache_path
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available())


def get_eval_dataloader(
    manifest_path: Optional[str] = None,
    cache_path: Optional[str] = None,
    batch_size: int = 128,
    num_workers: int = 0
) -> DataLoader:
    """
    Validation/test loader for the classifier: same preprocessing as training
    (classifier transform, ImageNet normalization), no augmentation, no synthetic data.
    """
    return get_augmented_dataloader(
        real_manifest_path=manifest_path,
        synthetic_manifest_path=None,
        batch_size=batch_size,
        shuffle=False,
        is_train=False,
        real_cache_path=cache_path,
        num_workers=num_workers
    )
