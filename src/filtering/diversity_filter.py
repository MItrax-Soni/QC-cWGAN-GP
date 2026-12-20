"""
Stage 4: Diversity Maximization Quality Filtering.
Selects the most diverse subset of synthetic faces using greedy max-min dispersion
in ResNet-18 feature space to guarantee wide coverage of the expression manifold.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.resnet_classifier import gan_to_imagenet


class DiversityFilter:
    """
    Selects a diverse subset of candidate synthetic faces via greedy facility location /
    max-min dispersion in feature space.
    """
    def __init__(self, feature_extractor: nn.Module, device: torch.device = torch.device("cpu")):
        self.feature_extractor = feature_extractor.to(device)
        self.device = device

    def extract_features(self, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Extracts L2-normalized 512-dim features from GAN-domain images in [-1, 1]."""
        self.feature_extractor.eval()
        out = []
        with torch.no_grad():
            for i in range(0, images.size(0), batch_size):
                x = gan_to_imagenet(images[i:i + batch_size].to(self.device))
                out.append(F.normalize(self.feature_extractor.extract_features(x), p=2, dim=1).cpu())
        return torch.cat(out)

    def select_diverse_subset(
        self,
        candidate_images: torch.Tensor,
        target_count: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Selects target_count most diverse samples from candidate_images.
        Args:
            candidate_images: Tensor of shape (P, 3, 64, 64).
            target_count: Target number of diverse images to retain.
        Returns:
            selected_indices: Tensor of selected indices.
            unselected_indices: Tensor of unselected indices.
        """
        num_candidates = candidate_images.size(0)
        if num_candidates <= target_count:
            return torch.arange(num_candidates, dtype=torch.long), torch.empty(0, dtype=torch.long)

        features = self.extract_features(candidate_images)  # (P, 512)

        # 1. Start with the sample closest to the mean centroid
        centroid = torch.mean(features, dim=0, keepdim=True)
        dist_to_centroid = torch.norm(features - centroid, dim=1)
        first_idx = int(torch.argmin(dist_to_centroid).item())

        # 2. Greedily add the candidate whose minimum distance to the selected pool is largest
        #    (vectorized: keep each candidate's running minimum distance to the pool).
        selected = [first_idx]
        min_dist = torch.cdist(features, features[first_idx:first_idx + 1], p=2).squeeze(1)
        min_dist[first_idx] = -1.0
        while len(selected) < target_count:
            best = int(torch.argmax(min_dist).item())
            selected.append(best)
            d_new = torch.cdist(features, features[best:best + 1], p=2).squeeze(1)
            min_dist = torch.minimum(min_dist, d_new)
            min_dist[selected] = -1.0
        chosen = set(selected)
        remaining = [i for i in range(num_candidates) if i not in chosen]

        selected_indices = torch.tensor(selected, dtype=torch.long)
        unselected_indices = torch.tensor(list(remaining), dtype=torch.long)

        return selected_indices, unselected_indices
