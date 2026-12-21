"""
Unit Tests for Adaptive Quality-Controlled Filtering Pipeline.
Tests Stage 1 (Critic-Score), Stage 2 (Feature Similarity),
Stage 3 (pHash Duplicate Detection), and Stage 4 (Diversity Maximization).
"""

import os
import sys
import unittest
import torch
from torch.utils.data import TensorDataset, DataLoader

# Ensure root path resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.generator import ConditionalGenerator
from src.models.critic import ConditionalCritic
from src.models.resnet_classifier import ResNetClassifier
from src.filtering.critic_filter import CriticFilter
from src.filtering.similarity_filter import SimilarityFilter
from src.filtering.duplicate_filter import DuplicateFilter
from src.filtering.diversity_filter import DiversityFilter
from src.filtering.adaptive_filter import AdaptiveQualityFilter


class TestQualityFiltering(unittest.TestCase):

    def setUp(self):
        self.device = torch.device("cpu")
        self.num_classes = 9
        self.latent_dim = 50

        # Lightweight models for testing
        self.netG = ConditionalGenerator(latent_dim=self.latent_dim, num_classes=self.num_classes, feature_maps=16).to(self.device)
        self.netD = ConditionalCritic(num_classes=self.num_classes, feature_maps=16, image_size=64).to(self.device)
        self.feature_extractor = ResNetClassifier(num_classes=self.num_classes, pretrained=False).to(self.device)

        # Create dummy validation loader with guaranteed representation of all classes
        val_imgs = torch.randn(27, 3, 64, 64)
        val_lbls = torch.tensor([i % self.num_classes for i in range(27)])
        self.val_loader = DataLoader(TensorDataset(val_imgs, val_lbls), batch_size=10)

        # Create dummy training loader with guaranteed representation of all classes
        train_imgs = torch.randn(27, 3, 64, 64)
        train_lbls = torch.tensor([i % self.num_classes for i in range(27)])
        self.train_loader = DataLoader(TensorDataset(train_imgs, train_lbls), batch_size=10)

    def test_stage1_critic_filter(self):
        """Verifies Stage 1 validation quantile calibration and candidate partitioning."""
        cfilter = CriticFilter(self.netD, quantile=0.5, device=self.device)
        threshs = cfilter.calibrate_thresholds(self.val_loader)
        self.assertTrue(len(threshs) > 0)

        cands = torch.randn(10, 3, 64, 64)
        acc, rej, scores, t = cfilter.filter_candidates(cands, class_id=0)

        self.assertEqual(len(acc) + len(rej), 10)
        self.assertEqual(len(scores), 10)

    def test_stage2_similarity_filter(self):
        """Verifies Stage 2 feature extraction and cosine similarity thresholding."""
        sfilter = SimilarityFilter(self.feature_extractor, min_cosine=0.1, max_cosine=0.99, device=self.device)
        sfilter.build_reference_pool(self.train_loader)

        cands = torch.randn(8, 3, 64, 64)
        acc, rej, sims = sfilter.filter_candidates(cands, class_id=0)
        self.assertEqual(len(acc) + len(rej), 8)
        self.assertEqual(len(sims), 8)

    def test_stage3_duplicate_filter(self):
        """Verifies Stage 3 perceptual hash filtering eliminates identical duplicates."""
        dfilter = DuplicateFilter(max_hamming_distance=2)

        torch.manual_seed(42)
        # Create 2 distinct structured images and 1 exact duplicate
        img1 = torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0)
        img2 = torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0)
        img3 = img1.clone()  # Exact duplicate of img1
        cands = torch.cat([img1, img2, img3], dim=0)

        acc, rej = dfilter.filter_candidates(cands)
        self.assertEqual(len(acc), 2)
        self.assertEqual(len(rej), 1)

    def test_stage4_diversity_filter(self):
        """Verifies Stage 4 greedy dispersion selects the requested number of diverse faces."""
        div_filter = DiversityFilter(self.feature_extractor, device=self.device)
        cands = torch.randn(15, 3, 64, 64)

        acc, rej = div_filter.select_diverse_subset(cands, target_count=5)
        self.assertEqual(len(acc), 5)
        self.assertEqual(len(rej), 10)
        # Ensure selected indices are unique
        self.assertEqual(len(set(acc.tolist())), 5)

    def test_stage3_rejects_copies_of_real_faces(self):
        """Stage 3 must reject a candidate that is a copy of a registered real training face."""
        dfilter = DuplicateFilter(max_hamming_distance=2)
        torch.manual_seed(0)
        real = torch.randn(3, 3, 64, 64).clamp(-1.0, 1.0)
        dfilter.register_reference_tensors(real)
        new = torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0)
        cands = torch.cat([real[1:2], new], dim=0)
        acc, rej = dfilter.filter_candidates(cands)
        self.assertEqual(rej.tolist(), [0])
        self.assertEqual(acc.tolist(), [1])

    def test_stage2_calibrated_bounds(self):
        """Stage 2 bounds calibrated on validation data are ordered and used for filtering."""
        sfilter = SimilarityFilter(self.feature_extractor, device=self.device)
        sfilter.build_reference_pool(self.train_loader)
        bounds = sfilter.calibrate_bounds(self.val_loader, lower_quantile=0.05, upper_quantile=0.95)
        self.assertEqual(set(bounds), set(range(self.num_classes)))
        for lo, hi in bounds.values():
            self.assertLessEqual(lo, hi)
        self.assertEqual(sfilter.bounds_for(0), bounds[0])

    def test_stage4_greedy_max_min_property(self):
        """Each greedily added sample is the farthest (max-min) from the previously selected pool."""
        div_filter = DiversityFilter(self.feature_extractor, device=self.device)
        torch.manual_seed(1)
        cands = torch.randn(12, 3, 64, 64)
        acc, _ = div_filter.select_diverse_subset(cands, target_count=4)
        feats = div_filter.extract_features(cands)
        d = torch.cdist(feats, feats)
        sel = acc.tolist()
        for k in range(1, len(sel)):
            pool = sel[:k]
            rest = [i for i in range(12) if i not in pool]
            best = max(rest, key=lambda i: d[i, pool].min().item())
            self.assertAlmostEqual(d[sel[k], pool].min().item(), d[best, pool].min().item(), places=5)


if __name__ == "__main__":
    unittest.main()
