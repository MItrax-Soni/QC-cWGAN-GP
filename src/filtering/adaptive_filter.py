"""
Adaptive Quality-Controlled Filtering Orchestrator.
Executes the complete 4-stage filtering pipeline for minority facial expression classes:
Stage 1: Critic-Score Filtering
Stage 2: Feature-Space Similarity Filtering
Stage 3: Perceptual Hash Duplicate Detection
Stage 4: Feature-Space Diversity Maximization
"""

import os
import sys
import pandas as pd
from typing import Dict, List, Any, Tuple
import torch
import torchvision.utils as vutils

# Ensure root path resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import project_path
from src.data.yolo_parser import id_to_class_name
from src.data.preprocessing import denormalize_tensor
from src.filtering.critic_filter import CriticFilter
from src.filtering.similarity_filter import SimilarityFilter
from src.filtering.duplicate_filter import DuplicateFilter
from src.filtering.diversity_filter import DiversityFilter


class AdaptiveQualityFilter:
    """
    Coordinates multi-stage adaptive quality filtering and dataset augmentation.
    """
    def __init__(
        self,
        generator: torch.nn.Module,
        critic: torch.nn.Module,
        feature_extractor: torch.nn.Module,
        latent_dim: int = 100,
        device: torch.device = torch.device("cpu"),
        filter_cfg: Dict[str, Any] = None
    ):
        if filter_cfg is None:
            from src.utils.config import load_config
            filter_cfg = load_config()["filtering"]
        self.cfg = filter_cfg
        self.generator = generator.to(device)
        self.critic = critic.to(device)
        self.feature_extractor = feature_extractor.to(device)
        self.latent_dim = latent_dim
        self.device = device

        s1, s2, s3 = filter_cfg["stage1_critic"], filter_cfg["stage2_similarity"], filter_cfg["stage3_duplicate"]
        self.stage1 = CriticFilter(self.critic, quantile=s1["validation_quantile"], device=device)
        self.stage2 = SimilarityFilter(
            self.feature_extractor,
            min_cosine=s2.get("min_cosine", 0.30),
            max_cosine=s2.get("max_cosine", 0.85),
            device=device
        )
        self.stage3 = DuplicateFilter(max_hamming_distance=s3["max_hamming_distance"])
        self.stage4 = DiversityFilter(self.feature_extractor, device=device)

    def calibrate(
        self,
        val_loader: torch.utils.data.DataLoader,
        train_loader: torch.utils.data.DataLoader,
        minority_classes: List[int] = None
    ) -> None:
        """Calibrates thresholds on validation data and builds real reference pools from training data."""
        s2 = self.cfg["stage2_similarity"]
        print("Calibrating Stage 1 validation thresholds...")
        self.stage1.calibrate_thresholds(val_loader)

        print("Building Stage 2 reference feature pool (real training faces)...")
        self.stage2.build_reference_pool(train_loader, max_per_class=s2.get("reference_pool_per_class", 2000))
        if s2.get("method", "fixed") == "validation_quantile":
            bounds = self.stage2.calibrate_bounds(
                val_loader,
                lower_quantile=s2["lower_quantile"],
                upper_quantile=s2["upper_quantile"],
                class_ids=minority_classes
            )
            for cid, (lo, hi) in sorted(bounds.items()):
                print(f"  Stage 2 bounds for class {cid} ({id_to_class_name(cid)}): [{lo:.4f}, {hi:.4f}]")

        if minority_classes:
            print("Registering Stage 3 pHashes of real training faces (memorization check)...")
            refs = []
            for imgs, labels in train_loader:
                keep = torch.isin(labels, torch.tensor(minority_classes))
                if keep.any():
                    refs.append(imgs[keep])
            if refs:
                self.stage3.register_reference_tensors(torch.cat(refs))
            print(f"  Registered {len(self.stage3.existing_hashes)} real reference hashes.")

    def filter_class(
        self,
        class_id: int,
        num_candidates: int,
        target_accepted: int
    ) -> Dict[str, Any]:
        """
        Executes the 4 filtering stages for a single emotion class.
        """
        cname = id_to_class_name(class_id)
        print(f"\n[Filtering Pipeline] Processing Class {class_id} ({cname}) | Candidates: {num_candidates}...")

        # 1. Synthesize candidate pool
        self.generator.eval()
        with torch.no_grad():
            chunks = []
            for start in range(0, num_candidates, 512):
                n = min(512, num_candidates - start)
                z = torch.randn(n, self.latent_dim, device=self.device)
                labels = torch.full((n,), class_id, dtype=torch.long, device=self.device)
                chunks.append(self.generator(z, labels).cpu())
            candidates = torch.cat(chunks)

        # 2. Stage 1: Critic-Score Filtering
        s1_acc, s1_rej, scores, thresh = self.stage1.filter_candidates(candidates, class_id)
        cand_s1 = candidates[s1_acc] if len(s1_acc) > 0 else torch.empty(0, 3, 64, 64)
        self.last_stage_sets = {"stage1": cand_s1}
        print(f" -> Stage 1 (Critic Filter, thresh={thresh:+.3f}): {len(cand_s1)} / {num_candidates} passed.")

        if len(cand_s1) == 0:
            return {
                "class_id": class_id, "class_name": cname, "candidates": num_candidates,
                "critic_accepted": 0, "similarity_accepted": 0, "unique_accepted": 0,
                "final_accepted": 0, "accepted_images": cand_s1, "rejected_images": candidates
            }

        # 3. Stage 2: Feature-Space Similarity Filtering
        s2_acc, s2_rej, sims = self.stage2.filter_candidates(cand_s1, class_id)
        cand_s2 = cand_s1[s2_acc] if len(s2_acc) > 0 else torch.empty(0, 3, 64, 64)
        self.last_stage_sets["stage12"] = cand_s2
        lo, hi = self.stage2.bounds_for(class_id)
        print(f" -> Stage 2 (Similarity Filter [{lo:.3f}, {hi:.3f}]): {len(cand_s2)} / {len(cand_s1)} passed.")

        if len(cand_s2) == 0:
            return {
                "class_id": class_id, "class_name": cname, "candidates": num_candidates,
                "critic_accepted": len(cand_s1), "similarity_accepted": 0, "unique_accepted": 0,
                "final_accepted": 0, "accepted_images": cand_s2, "rejected_images": candidates
            }

        # 4. Stage 3: Perceptual Hash Duplicate Filtering
        s3_acc, s3_rej = self.stage3.filter_candidates(cand_s2)
        cand_s3 = cand_s2[s3_acc] if len(s3_acc) > 0 else torch.empty(0, 3, 64, 64)
        self.last_stage_sets["stage123"] = cand_s3
        print(f" -> Stage 3 (pHash Unique Filter): {len(cand_s3)} / {len(cand_s2)} passed.")

        if len(cand_s3) == 0:
            return {
                "class_id": class_id, "class_name": cname, "candidates": num_candidates,
                "critic_accepted": len(cand_s1), "similarity_accepted": len(cand_s2),
                "unique_accepted": 0, "final_accepted": 0, "accepted_images": cand_s3,
                "rejected_images": candidates
            }

        # 5. Stage 4: Feature-Space Diversity Maximization
        s4_acc, s4_rej = self.stage4.select_diverse_subset(cand_s3, target_accepted)
        final_accepted = cand_s3[s4_acc]
        print(f" -> Stage 4 (Diversity Maximization): {len(final_accepted)} final accepted.")

        return {
            "class_id": class_id,
            "class_name": cname,
            "candidates": num_candidates,
            "critic_accepted": len(cand_s1),
            "similarity_accepted": len(cand_s2),
            "unique_accepted": len(cand_s3),
            "final_accepted": len(final_accepted),
            "accepted_images": final_accepted,
            "rejected_images": candidates[s1_rej]
        }

    def execute_quality_filtering(
        self,
        minority_classes: List[int],
        candidates_per_class: int = 100,
        target_per_class: int = 40,
        output_dir: str = project_path("data", "synthetic"),
        stats_path: str = project_path("results", "tables", "filtering_statistics.csv"),
        ablation_dir: str = None,
        seed: int = 0
    ) -> pd.DataFrame:
        """
        Executes adaptive filtering across all specified minority classes and saves accepted images.

        If ablation_dir is given, also saves, per stage prefix (stage1, stage12, stage123), a random
        subset of that stage's survivors of the same size as the final set (or all survivors if
        fewer), so the classifier ablation compares sets of equal size that differ only in filtering.
        """
        os.makedirs(output_dir, exist_ok=True)
        stats = []
        manifest_rows = []
        ablation_rows: Dict[str, list] = {}
        rng = torch.Generator().manual_seed(seed)

        for cid in minority_classes:
            self.last_stage_sets = {}
            res = self.filter_class(cid, candidates_per_class, target_per_class)
            cname = res["class_name"]

            if ablation_dir:
                n_final = max(res["final_accepted"], 1)
                for tag, imgs in self.last_stage_sets.items():
                    k = min(n_final, len(imgs))
                    pick = torch.randperm(len(imgs), generator=rng)[:k]
                    rows = ablation_rows.setdefault(tag, [])
                    tag_dir = os.path.join(ablation_dir, tag)
                    rows.extend(_save_images(imgs[pick], tag_dir, cname, cid, prefix=f"{tag}_{cname}"))

            stats.append({
                "Class": cname,
                "Class_ID": cid,
                "Candidates": res["candidates"],
                "Critic_Accepted": res["critic_accepted"],
                "Similarity_Accepted": res["similarity_accepted"],
                "Unique_Samples": res["unique_accepted"],
                "Final_Accepted": res["final_accepted"]
            })

            # Save accepted synthetic images
            manifest_rows.extend(_save_images(res["accepted_images"], output_dir, cname, cid, prefix=f"syn_{cname}"))

        stats_df = pd.DataFrame(stats)
        table_path = stats_path
        os.makedirs(os.path.dirname(table_path), exist_ok=True)
        stats_df.to_csv(table_path, index=False)
        print(f"\nFiltering statistics saved to: {table_path}")

        # Save synthetic manifest
        syn_manifest_df = pd.DataFrame(manifest_rows)
        syn_manifest_path = os.path.join(output_dir, "synthetic_manifest.csv")
        syn_manifest_df.to_csv(syn_manifest_path, index=False)
        print(f"Synthetic manifest saved: {len(syn_manifest_df)} samples -> {syn_manifest_path}")

        for tag, rows in ablation_rows.items():
            path = os.path.join(ablation_dir, tag, "synthetic_manifest.csv")
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"Ablation set '{tag}': {len(rows)} samples -> {path}")

        return stats_df


def _save_images(images: torch.Tensor, root: str, cname: str, cid: int, prefix: str) -> list:
    """Saves GAN-domain images under root/cname/ and returns manifest rows with paths relative to root."""
    cls_out = os.path.join(root, cname)
    os.makedirs(cls_out, exist_ok=True)
    rows = []
    for idx in range(len(images)):
        img_path = os.path.join(cls_out, f"{prefix}_{idx:04d}.png")
        vutils.save_image(denormalize_tensor(images[idx]), img_path)
        rows.append({
            "image_path": os.path.relpath(img_path, root),
            "class_id": cid,
            "class_name": cname,
            "is_synthetic": True
        })
    return rows


def run_adaptive_filtering_pipeline(
    checkpoint_path: str = project_path("experiments", "cwgan_gp_1000ep", "checkpoints", "latest.pt"),
    val_manifest: str = project_path("data", "splits", "valid_manifest.csv"),
    train_manifest: str = project_path("data", "splits", "train_manifest.csv"),
    output_dir: str = project_path("data", "synthetic"),
    minority_classes: List[int] = None,
    candidates_per_class: int = None,
    target_per_class: int = None,
    device: torch.device = None,
    val_cache: str = None,
    train_cache: str = None,
    stats_path: str = project_path("results", "tables", "filtering_statistics.csv"),
    ablation_dir: str = project_path("data", "synthetic_ablation")
):
    """
    Convenience top-level function executing the full adaptive filtering pipeline.
    Candidate/target counts default to configs/config.yaml (filtering section).
    Optional face caches (src/data/face_cache.py) replace the manifest-based loaders.
    """
    from src.models.generator import ConditionalGenerator
    from src.models.critic import ConditionalCritic
    from src.models.resnet_classifier import ResNetClassifier
    from src.data.dataset import get_dataloader
    from src.training.checkpoint import load_model_weights, GENERATOR_STATE_KEYS, CRITIC_STATE_KEYS
    from src.utils.config import load_config
    from src.utils.device import get_device

    cfg = load_config()
    fcfg = cfg["filtering"]
    if device is None:
        device = get_device()
    if minority_classes is None:
        minority_classes = fcfg.get("minority_classes", [1, 7])
    candidates_per_class = candidates_per_class or fcfg["candidates_per_class"]
    target_per_class = target_per_class or fcfg["target_per_class"]

    print(f"\n=======================================================")
    print(f"Executing 4-Stage Adaptive Quality Filtering Pipeline")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device} | Minorities: {minority_classes} | "
          f"Candidates/class: {candidates_per_class} | Target/class: {target_per_class}")
    print(f"=======================================================\n")

    gen = ConditionalGenerator(latent_dim=cfg["models"]["latent_dim"], num_classes=9).to(device)
    critic = ConditionalCritic(num_classes=9).to(device)
    feat_extractor = ResNetClassifier(num_classes=9, pretrained=True).to(device)

    load_model_weights(gen, checkpoint_path, GENERATOR_STATE_KEYS, device)
    load_model_weights(critic, checkpoint_path, CRITIC_STATE_KEYS, device)

    filter_system = AdaptiveQualityFilter(
        generator=gen,
        critic=critic,
        feature_extractor=feat_extractor,
        latent_dim=cfg["models"]["latent_dim"],
        device=device,
        filter_cfg=fcfg
    )

    if val_cache and train_cache:
        from src.data.face_cache import get_cached_dataloader
        val_loader = get_cached_dataloader(val_cache, batch_size=256, shuffle=False, drop_last=False)
        train_loader = get_cached_dataloader(train_cache, batch_size=256, shuffle=False, drop_last=False)
    else:
        val_loader = get_dataloader(val_manifest, batch_size=64, shuffle=False, drop_last=False)
        train_loader = get_dataloader(train_manifest, batch_size=64, shuffle=False, drop_last=False)

    filter_system.calibrate(val_loader, train_loader, minority_classes=minority_classes)
    return filter_system.execute_quality_filtering(
        minority_classes=minority_classes,
        candidates_per_class=candidates_per_class,
        target_per_class=target_per_class,
        output_dir=output_dir,
        stats_path=stats_path,
        ablation_dir=ablation_dir
    )
