"""
Pre-cropped face cache.

Decoding the full-resolution JPEG and cropping the face for every sample in every
epoch makes GAN training CPU-bound. This module runs the exact same pipeline as
FacialExpressionDataset (YOLO box -> crop with margin -> bilinear resize) once per
manifest, stores the result as uint8 arrays, and serves it from memory.

The tensors produced are identical to FacialExpressionDataset's: ToTensor (/255)
followed by Normalize(0.5, 0.5) -> [-1, 1].
"""

import os
import sys
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import DATASET_ZIP
from src.data.dataset import FacialExpressionDataset

_worker_ds = None


def _init_worker(manifest_path: str, source: str, image_size: int, margin_ratio: float):
    global _worker_ds
    _worker_ds = FacialExpressionDataset(
        manifest=manifest_path, zip_path=source, image_size=image_size, margin_ratio=margin_ratio
    )
    _worker_ds.resize = T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR)


def _process_chunk(indices) -> Tuple[np.ndarray, np.ndarray]:
    ds = _worker_ds
    imgs = np.empty((len(indices), ds.image_size, ds.image_size, 3), dtype=np.uint8)
    labels = np.empty(len(indices), dtype=np.int64)
    for j, idx in enumerate(indices):
        imgs[j] = np.asarray(ds.resize(ds.load_face(idx)), dtype=np.uint8)
        labels[j] = int(ds.df.iloc[idx]["class_id"])
    return imgs, labels


def build_face_cache(
    manifest_path: str,
    output_path: str,
    source: str = DATASET_ZIP,
    image_size: int = 64,
    margin_ratio: float = 0.05,
    num_workers: int = None,
    chunk_size: int = 512,
) -> str:
    """Crops and resizes every face in `manifest_path` and saves them to `output_path` (.npz)."""
    num_workers = num_workers or os.cpu_count() or 1
    n = len(FacialExpressionDataset(manifest=manifest_path, zip_path=source).df)
    chunks = [list(range(i, min(i + chunk_size, n))) for i in range(0, n, chunk_size)]

    start = time.time()
    init_args = (manifest_path, source, image_size, margin_ratio)
    if num_workers == 1:
        _init_worker(*init_args)
        results = [_process_chunk(c) for c in chunks]
    else:
        with ProcessPoolExecutor(max_workers=num_workers, initializer=_init_worker, initargs=init_args) as pool:
            results = list(pool.map(_process_chunk, chunks))
    images = np.concatenate([r[0] for r in results])
    labels = np.concatenate([r[1] for r in results])

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(output_path, images=images, labels=labels, image_size=image_size, margin_ratio=margin_ratio)
    print(f"Face cache: {n} faces from {os.path.basename(manifest_path)} -> {output_path} "
          f"({images.nbytes / 1e6:.0f} MB, {time.time() - start:.0f}s, {num_workers} workers)")
    return output_path


class CachedFaceDataset(Dataset):
    """Serves faces from a cache built by build_face_cache, normalized to [-1, 1]."""

    def __init__(self, cache_path: str):
        if not os.path.isfile(cache_path):
            raise FileNotFoundError(f"Face cache not found: {cache_path}")
        data = np.load(cache_path)
        # (N, H, W, C) uint8 -> (N, C, H, W) uint8, kept compact; normalized per batch item.
        self.images = torch.from_numpy(data["images"]).permute(0, 3, 1, 2).contiguous()
        self.labels = torch.from_numpy(data["labels"]).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx].float().div_(255.0).sub_(0.5).div_(0.5)
        return img, self.labels[idx]


def get_cached_dataloader(
    cache_path: str,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
) -> DataLoader:
    return DataLoader(
        CachedFaceDataset(cache_path),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a pre-cropped 64x64 face cache from a manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default=DATASET_ZIP, help="Dataset zip or extracted folder")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    build_face_cache(args.manifest, args.output, source=args.source, num_workers=args.workers)
