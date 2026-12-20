"""
Stage 3: Duplicate and Perceptual Hash Quality Filtering.
Employs perceptual hashing (pHash) to detect exact and near-duplicates against
real training faces and previously accepted synthetic samples.
"""

from typing import Tuple, List
import numpy as np
import torch
from PIL import Image
import imagehash

from src.data.preprocessing import tensor_to_pil


def _phash_bits(img: Image.Image) -> np.uint64:
    """64-bit pHash packed into one unsigned integer."""
    bits = imagehash.phash(img).hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.array([bin(int(v)).count("1") for v in x])


class DuplicateFilter:
    """
    Computes perceptual hashes and filters near-duplicate faces using Hamming distance,
    both against registered real training faces (memorization) and against already
    accepted synthetic samples (repetition / mode collapse).
    """
    def __init__(self, max_hamming_distance: int = 4):
        self.max_hamming_distance = max_hamming_distance
        self.existing_hashes = np.empty(0, dtype=np.uint64)

    def register_reference_images(self, images: List[Image.Image]) -> None:
        """Computes and registers perceptual hashes for real baseline images."""
        new = np.array([_phash_bits(img) for img in images], dtype=np.uint64)
        self.existing_hashes = np.concatenate([self.existing_hashes, new])

    def register_reference_tensors(self, images: torch.Tensor) -> None:
        """Same as register_reference_images, for GAN-domain tensors in [-1, 1]."""
        self.register_reference_images([tensor_to_pil(images[i]) for i in range(images.size(0))])

    def filter_candidates(
        self,
        candidate_images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Filters candidates against existing hashes and newly accepted hashes.
        Args:
            candidate_images: Tensor of shape (K, 3, 64, 64) in [-1, 1].
        Returns:
            accepted_indices: Tensor of unique candidate indices.
            rejected_indices: Tensor of duplicate candidate indices.
        """
        accepted, rejected = [], []
        pool = np.empty(len(self.existing_hashes) + candidate_images.size(0), dtype=np.uint64)
        pool[:len(self.existing_hashes)] = self.existing_hashes
        n_pool = len(self.existing_hashes)

        for idx in range(candidate_images.size(0)):
            h = _phash_bits(tensor_to_pil(candidate_images[idx]))
            if n_pool > 0 and _popcount(np.bitwise_xor(pool[:n_pool], h)).min() <= self.max_hamming_distance:
                rejected.append(idx)
            else:
                accepted.append(idx)
                pool[n_pool] = h
                n_pool += 1

        return (
            torch.tensor(accepted, dtype=torch.long),
            torch.tensor(rejected, dtype=torch.long)
        )
