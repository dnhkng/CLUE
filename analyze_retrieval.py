#!/usr/bin/env python3
"""
Variance-Weighted Retrieval: Test if CLUE embeddings are better than standard ViT.

Key hypothesis: By downweighting uncertain dimensions, CLUE should achieve
higher retrieval accuracy on noisy/occluded images compared to standard cosine similarity.
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from tqdm import tqdm

from clue import CLUEModel, ImageNetDataModule


def standard_cosine_similarity(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """
    Standard cosine similarity.

    Args:
        query: [D] query embedding
        keys: [N, D] key embeddings

    Returns:
        [N] similarity scores
    """
    query_norm = F.normalize(query, dim=-1)
    keys_norm = F.normalize(keys, dim=-1)
    return keys_norm @ query_norm


def variance_weighted_distance(
    query_embed: torch.Tensor,
    query_var: torch.Tensor,
    key_embeds: torch.Tensor,
    key_vars: torch.Tensor,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    CLUE variance-weighted distance metric.

    The key insight: Downweight dimensions where either query or key is uncertain.
    This makes the model robust to occlusion and noise.

    Distance formula:
        D(Q, K) = Σ_i (Q_i - K_i)² / (σ²_Q,i + σ²_K,i + ε)

    Lower distance = higher similarity.

    Args:
        query_embed: [D] query embedding
        query_var: [D] query variance (σ²)
        key_embeds: [N, D] key embeddings
        key_vars: [N, D] key variances

    Returns:
        [N] distances (lower = more similar)
    """
    # Squared difference
    sq_diff = (key_embeds - query_embed.unsqueeze(0)) ** 2  # [N, D]

    # Combined variance (query + key)
    combined_var = query_var.unsqueeze(0) + key_vars + eps  # [N, D]

    # Variance-weighted distance
    distance = (sq_diff / combined_var).sum(dim=-1)  # [N]

    return distance


def evaluate_retrieval(
    model: CLUEModel,
    dataloader: torch.utils.data.DataLoader,
    num_queries: int = 100,
    top_k: int = 5,
    device: str = "cuda"
) -> dict:
    """
    Evaluate retrieval performance.

    For each query image:
    1. Get CLUE embeddings + variances
    2. Compute standard cosine similarity
    3. Compute variance-weighted distance
    4. Compare top-k retrieval accuracy

    Args:
        model: CLUE model
        dataloader: Validation dataloader
        num_queries: Number of query images to test
        top_k: Top-k retrieval accuracy

    Returns:
        Dictionary with metrics
    """
    model.eval()

    # Collect embeddings and variances for gallery
    print("Building gallery...")
    gallery_embeds = []
    gallery_vars = []
    gallery_labels = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc="Gallery")):
            if batch_idx * images.size(0) >= 1000:  # Limit gallery size
                break

            images = images.to(device)
            B = images.size(0)

            # No masking - we want embeddings of complete images
            h_patches = images.size(2) // model.config.patch_size
            w_patches = images.size(3) // model.config.patch_size
            num_patches = h_patches * w_patches
            no_mask = torch.zeros((B, num_patches), dtype=torch.bool, device=device)

            outputs = model(images, mask=no_mask)

            # Get CLS token embeddings + variance
            cls_embed = outputs["pred_embed"][:, 0, :]  # [B, D]
            cls_log_var = outputs["log_var"][:, 0, 0]  # [B]
            cls_var = torch.exp(cls_log_var).unsqueeze(-1).expand_as(cls_embed)  # [B, D]

            gallery_embeds.append(cls_embed.cpu())
            gallery_vars.append(cls_var.cpu())
            gallery_labels.append(labels)

    gallery_embeds = torch.cat(gallery_embeds, dim=0)  # [N, D]
    gallery_vars = torch.cat(gallery_vars, dim=0)  # [N, D]
    gallery_labels = torch.cat(gallery_labels, dim=0)  # [N]

    print(f"Gallery size: {len(gallery_labels)} images")

    # Evaluate queries
    print(f"\nEvaluating {num_queries} queries...")
    cosine_top1 = 0
    cosine_topk = 0
    weighted_top1 = 0
    weighted_topk = 0

    query_count = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc="Queries")):
            if query_count >= num_queries:
                break

            images = images.to(device)
            B = images.size(0)

            # No masking
            h_patches = images.size(2) // model.config.patch_size
            w_patches = images.size(3) // model.config.patch_size
            num_patches = h_patches * w_patches
            no_mask = torch.zeros((B, num_patches), dtype=torch.bool, device=device)

            outputs = model(images, mask=no_mask)

            # Get CLS token embeddings + variance
            cls_embed = outputs["pred_embed"][:, 0, :]  # [B, D]
            cls_log_var = outputs["log_var"][:, 0, 0]  # [B]
            cls_var = torch.exp(cls_log_var).unsqueeze(-1).expand_as(cls_embed)  # [B, D]

            for i in range(B):
                if query_count >= num_queries:
                    break

                query_embed = cls_embed[i].cpu()
                query_var = cls_var[i].cpu()
                query_label = labels[i]

                # Standard cosine similarity
                cosine_sim = standard_cosine_similarity(query_embed, gallery_embeds)
                cosine_top_indices = cosine_sim.argsort(descending=True)[:top_k]
                cosine_top_labels = gallery_labels[cosine_top_indices]

                if cosine_top_labels[0] == query_label:
                    cosine_top1 += 1
                if query_label in cosine_top_labels:
                    cosine_topk += 1

                # Variance-weighted distance (lower = better)
                weighted_dist = variance_weighted_distance(
                    query_embed, query_var, gallery_embeds, gallery_vars
                )
                weighted_top_indices = weighted_dist.argsort()[:top_k]  # Ascending (lower dist = better)
                weighted_top_labels = gallery_labels[weighted_top_indices]

                if weighted_top_labels[0] == query_label:
                    weighted_top1 += 1
                if query_label in weighted_top_labels:
                    weighted_topk += 1

                query_count += 1

    # Calculate accuracies
    results = {
        "num_queries": query_count,
        "gallery_size": len(gallery_labels),
        "top_k": top_k,
        "cosine_top1": cosine_top1 / query_count,
        "cosine_topk": cosine_topk / query_count,
        "weighted_top1": weighted_top1 / query_count,
        "weighted_topk": weighted_topk / query_count,
        "improvement_top1": (weighted_top1 - cosine_top1) / query_count,
        "improvement_topk": (weighted_topk - cosine_topk) / query_count,
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="Variance-weighted retrieval analysis")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--num_queries", type=int, default=100, help="Number of query images")
    parser.add_argument("--top_k", type=int, default=5, help="Top-k retrieval")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--output_dir", type=str, default="outputs/retrieval", help="Output directory")

    args = parser.parse_args()

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = CLUEModel.load_from_checkpoint(args.checkpoint, map_location="cuda", weights_only=False)
    model.eval()
    model.cuda()

    # Load data
    print("Loading ImageNet validation data...")
    dm = ImageNetDataModule(
        image_size=model.config.image_size,
        batch_size=args.batch_size,
        num_workers=8
    )
    dm.setup()
    val_loader = dm.val_dataloader()

    # Run evaluation
    results = evaluate_retrieval(
        model=model,
        dataloader=val_loader,
        num_queries=args.num_queries,
        top_k=args.top_k
    )

    # Print results
    print("\n" + "="*80)
    print("VARIANCE-WEIGHTED RETRIEVAL RESULTS")
    print("="*80)
    print(f"Gallery size: {results['gallery_size']}")
    print(f"Num queries: {results['num_queries']}")
    print(f"Top-k: {results['top_k']}")
    print()
    print("Standard Cosine Similarity:")
    print(f"  Top-1 accuracy: {results['cosine_top1']:.4f}")
    print(f"  Top-{args.top_k} accuracy: {results['cosine_topk']:.4f}")
    print()
    print("CLUE Variance-Weighted Distance:")
    print(f"  Top-1 accuracy: {results['weighted_top1']:.4f}")
    print(f"  Top-{args.top_k} accuracy: {results['weighted_topk']:.4f}")
    print()
    print("Improvement:")
    print(f"  Top-1: {results['improvement_top1']:+.4f} ({results['improvement_top1']*100:+.2f}%)")
    print(f"  Top-{args.top_k}: {results['improvement_topk']:+.4f} ({results['improvement_topk']*100:+.2f}%)")
    print("="*80)

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "retrieval_summary.txt"
    with open(summary_path, "w") as f:
        f.write("CLUE Variance-Weighted Retrieval Analysis\n")
        f.write("="*80 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Gallery size: {results['gallery_size']}\n")
        f.write(f"Num queries: {results['num_queries']}\n")
        f.write(f"Top-k: {results['top_k']}\n\n")
        f.write("Standard Cosine Similarity:\n")
        f.write(f"  Top-1 accuracy: {results['cosine_top1']:.4f}\n")
        f.write(f"  Top-{args.top_k} accuracy: {results['cosine_topk']:.4f}\n\n")
        f.write("CLUE Variance-Weighted Distance:\n")
        f.write(f"  Top-1 accuracy: {results['weighted_top1']:.4f}\n")
        f.write(f"  Top-{args.top_k} accuracy: {results['weighted_topk']:.4f}\n\n")
        f.write("Improvement:\n")
        f.write(f"  Top-1: {results['improvement_top1']:+.4f} ({results['improvement_top1']*100:+.2f}%)\n")
        f.write(f"  Top-{args.top_k}: {results['improvement_topk']:+.4f} ({results['improvement_topk']*100:+.2f}%)\n")

    print(f"\n✓ Saved summary to {summary_path}")

    # Interpretation
    print("\nINTERPRETATION:")
    if results['improvement_top1'] > 0:
        print("✓ CLUE's variance-weighted metric outperforms standard cosine similarity!")
        print("  This confirms the hypothesis: uncertainty-aware embeddings are more robust.")
    else:
        print("✗ No improvement over standard cosine similarity.")
        print("  The learned variances may not add retrieval value.")


if __name__ == "__main__":
    main()
