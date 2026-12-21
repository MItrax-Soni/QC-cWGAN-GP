"""
Stage 2: Feature-Space Similarity Quality Filtering.
Computes cosine similarity in ResNet-18 embedding space against real reference faces.
Filters out memorized replicas (excessive similarity) and semantic outliers (too distant).

Bounds can be fixed (min_cosine, max_cosine) or calibrated per class on held-out
validation faces: for each validation face, the nearest-neighbour cosine similarity to
the real training reference pool is computed, and the lower/upper quantiles of that
distribution become the class bounds. A synthetic face is then accepted only if its
nearest-real-neighbour similarity lies in the range typical of genuinely new real faces.
ResNet features are non-negative (post-ReLU), so cosine similarities between unrelated
faces are already high; fixed bounds such as [0.20, 0.95] therefore reject nothing.
"""

from typing import Tuple, List, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.resnet_classifier import gan_to_imagenet


class SimilarityFilter:
    """
    Evaluates cosine similarity of candidate faces against a reference pool of real faces.
    """
    def __init__(
        self,
        feature_extractor: nn.Module,
        min_cosine: float = 0.25,
        max_cosine: float = 0.95,
        device: torch.device = torch.device("cpu")
    ):
        self.feature_extractor = feature_extractor.to(device)
        self.min_cosine = min_cosine
        self.max_cosine = max_cosine
        self.device = device
        self.reference_embeddings: Dict[int, torch.Tensor] = {}
        self.class_bounds: Dict[int, Tuple[float, float]] = {}

    def extract_features(self, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Extracts L2-normalized 512-dim features from GAN-domain images in [-1, 1]."""
        self.feature_extractor.eval()
        out = []
        with torch.no_grad():
            for i in range(0, images.size(0), batch_size):
                x = gan_to_imagenet(images[i:i + batch_size].to(self.device))
                out.append(F.normalize(self.feature_extractor.extract_features(x), p=2, dim=1).cpu())
        return torch.cat(out) if out else torch.empty(0, 512)

    def build_reference_pool(self, real_loader: torch.utils.data.DataLoader, max_per_class: int = 500) -> None:
        """
        Builds a normalized reference feature pool from real training images.
        """
        feats_by_class: Dict[int, List[torch.Tensor]] = {}

        for imgs, labels in real_loader:
            feats = self.extract_features(imgs)
            for f, lbl in zip(feats, labels.tolist()):
                if lbl not in feats_by_class:
                    feats_by_class[lbl] = []
                if len(feats_by_class[lbl]) < max_per_class:
                    feats_by_class[lbl].append(f)

        for cid, flist in feats_by_class.items():
            self.reference_embeddings[cid] = torch.stack(flist, dim=0)

    def nearest_similarity(self, features: torch.Tensor, class_id: int) -> torch.Tensor:
        """Cosine similarity of each feature row to its nearest real reference of `class_id`."""
        if class_id not in self.reference_embeddings:
            raise KeyError(f"Reference pool for class {class_id} has not been built!")
        return torch.matmul(features, self.reference_embeddings[class_id].T).max(dim=1).values

    def calibrate_bounds(
        self,
        val_loader: torch.utils.data.DataLoader,
        lower_quantile: float = 0.05,
        upper_quantile: float = 0.99,
        class_ids: Optional[List[int]] = None
    ) -> Dict[int, Tuple[float, float]]:
        """
        Sets per-class bounds from held-out validation faces (never test data).
        Must be called after build_reference_pool.
        """
        feats_by_class: Dict[int, List[torch.Tensor]] = {}
        for imgs, labels in val_loader:
            feats = self.extract_features(imgs)
            for f, lbl in zip(feats, labels.tolist()):
                if class_ids is None or lbl in class_ids:
                    feats_by_class.setdefault(lbl, []).append(f)

        for cid, flist in feats_by_class.items():
            if cid not in self.reference_embeddings:
                continue
            sims = self.nearest_similarity(torch.stack(flist), cid).numpy()
            self.class_bounds[cid] = (
                float(np.quantile(sims, lower_quantile)),
                float(np.quantile(sims, upper_quantile)),
            )
        return self.class_bounds

    def bounds_for(self, class_id: int) -> Tuple[float, float]:
        return self.class_bounds.get(class_id, (self.min_cosine, self.max_cosine))

    def filter_candidates(
        self,
        candidate_images: torch.Tensor,
        class_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
        """
        Filters candidates based on cosine similarity to real faces of the same class.
        Args:
            candidate_images: Tensor of shape (M, 3, 64, 64).
            class_id: Target class label.
        Returns:
            accepted_indices: Tensor of accepted indices.
            rejected_indices: Tensor of rejected indices.
            max_similarities: Maximum cosine similarity for each candidate.
        """
        max_sims = self.nearest_similarity(self.extract_features(candidate_images), class_id)
        low, high = self.bounds_for(class_id)

        accepted_mask = (max_sims >= low) & (max_sims <= high)
        accepted_indices = torch.where(accepted_mask)[0]
        rejected_indices = torch.where(~accepted_mask)[0]

        return accepted_indices, rejected_indices, max_sims.tolist()
