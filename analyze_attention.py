#!/usr/bin/env python3
"""Analyze attention maps and embedding similarity for CLUE."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torchvision import transforms

from clue import CLUEModel


def load_model(checkpoint_path: str, device: str = "cuda") -> CLUEModel:
    """Load trained model from checkpoint."""
    model = CLUEModel.load_from_checkpoint(checkpoint_path, weights_only=False, map_location=device)
    model.eval()
    model.to(device)
    return model


def get_attention_and_embeddings(model: CLUEModel, image: torch.Tensor):
    """Extract attention maps and embeddings from model."""
    with torch.no_grad():
        # Create mask of all False = no masking (analyze all patches)
        B = 1
        num_patches = (model.config.image_size // model.config.patch_size) ** 2
        no_mask = torch.zeros(B, num_patches, dtype=torch.bool, device=image.device)

        # Forward pass with attention output and NO masking
        outputs = model(image.unsqueeze(0), mask=no_mask, output_attentions=True)

        # Get attention weights from last layer (most semantic)
        attentions = outputs["attentions"]  # List of [B, num_heads, T, T]
        last_layer_attn = attentions[-1][0]  # [num_heads, T, T]

        # Average across heads
        avg_attn = last_layer_attn.mean(dim=0)  # [T, T]

        # Get predicted embeddings (normalized)
        pred_embed = F.normalize(outputs["pred_embed"][0], dim=-1)  # [T, hidden_size]

        return avg_attn, pred_embed


def visualize_attention_map(
    image_np: np.ndarray,
    attention: torch.Tensor,
    query_idx: int,
    patch_size: int,
    output_path: Path,
):
    """Visualize attention map for a specific query patch."""
    # attention: [T, T] where T = num_patches + 1 (CLS token)
    # Skip CLS token (index 0)
    attn_from_query = attention[query_idx + 1, 1:].cpu().numpy()  # Skip CLS in both dims

    # Reshape to 2D grid
    num_patches = int(math.sqrt(len(attn_from_query)))
    attn_map = attn_from_query.reshape(num_patches, num_patches)

    # Get query patch position
    query_pos = query_idx
    query_row = query_pos // num_patches
    query_col = query_pos % num_patches

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image_np)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Mark query patch on image
    h, w = image_np.shape[:2]
    patch_h = h // num_patches
    patch_w = w // num_patches

    query_rect_y = query_row * patch_h
    query_rect_x = query_col * patch_w

    axes[0].add_patch(plt.Rectangle(
        (query_rect_x, query_rect_y), patch_w, patch_h,
        fill=False, edgecolor='red', linewidth=3
    ))
    axes[0].text(
        query_rect_x + patch_w/2, query_rect_y + patch_h/2,
        'Q', color='red', fontsize=20, ha='center', va='center',
        fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

    # Attention map
    im = axes[1].imshow(attn_map, cmap='hot', interpolation='nearest')
    axes[1].set_title("Attention Map\n(Long-range & Object-centric)")
    axes[1].axis("off")

    # Mark query position on attention map
    axes[1].add_patch(plt.Rectangle(
        (query_col - 0.5, query_row - 0.5), 1, 1,
        fill=False, edgecolor='cyan', linewidth=2
    ))
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    # Overlay on image
    axes[2].imshow(image_np, alpha=0.6)

    # Resize attention map to image size
    import cv2
    attn_resized = cv2.resize(attn_map, (w, h), interpolation=cv2.INTER_LINEAR)
    axes[2].imshow(attn_resized, cmap='hot', alpha=0.4)

    axes[2].add_patch(plt.Rectangle(
        (query_rect_x, query_rect_y), patch_w, patch_h,
        fill=False, edgecolor='red', linewidth=3
    ))
    axes[2].set_title("Attention Overlay")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_embedding_similarity(
    image_np: np.ndarray,
    embeddings: torch.Tensor,
    query_idx: int,
    patch_size: int,
    output_path: Path,
):
    """Visualize embedding similarity for a specific query patch."""
    # embeddings: [T, hidden_size] where T = num_patches + 1 (CLS token)
    # Skip CLS token
    patch_embeddings = embeddings[1:]  # [num_patches, hidden_size]

    # Get query embedding
    query_embed = patch_embeddings[query_idx].unsqueeze(0)  # [1, hidden_size]

    # Compute cosine similarity with all patches
    similarities = (query_embed @ patch_embeddings.T).squeeze(0).cpu().numpy()  # [num_patches]

    # Reshape to 2D grid
    num_patches = int(math.sqrt(len(similarities)))
    sim_map = similarities.reshape(num_patches, num_patches)

    # Get query patch position
    query_row = query_idx // num_patches
    query_col = query_idx % num_patches

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image_np)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Mark query patch
    h, w = image_np.shape[:2]
    patch_h = h // num_patches
    patch_w = w // num_patches

    query_rect_y = query_row * patch_h
    query_rect_x = query_col * patch_w

    axes[0].add_patch(plt.Rectangle(
        (query_rect_x, query_rect_y), patch_w, patch_h,
        fill=False, edgecolor='red', linewidth=3
    ))
    axes[0].text(
        query_rect_x + patch_w/2, query_rect_y + patch_h/2,
        'Q', color='red', fontsize=20, ha='center', va='center',
        fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

    # Embedding similarity map
    im = axes[1].imshow(sim_map, cmap='viridis', interpolation='nearest', vmin=0, vmax=1)
    axes[1].set_title("Embedding Similarity\n(Object-level Structure)")
    axes[1].axis("off")

    # Mark query position
    axes[1].add_patch(plt.Rectangle(
        (query_col - 0.5, query_row - 0.5), 1, 1,
        fill=False, edgecolor='red', linewidth=2
    ))
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    # Overlay on image
    axes[2].imshow(image_np, alpha=0.6)

    # Resize similarity map to image size
    import cv2
    sim_resized = cv2.resize(sim_map, (w, h), interpolation=cv2.INTER_LINEAR)
    axes[2].imshow(sim_resized, cmap='viridis', alpha=0.4, vmin=0, vmax=1)

    axes[2].add_patch(plt.Rectangle(
        (query_rect_x, query_rect_y), patch_w, patch_h,
        fill=False, edgecolor='red', linewidth=3
    ))
    axes[2].set_title("Similarity Overlay")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def compute_attention_statistics(attention: torch.Tensor, query_idx: int) -> dict:
    """Compute statistics about attention patterns."""
    # Skip CLS token
    attn_from_query = attention[query_idx + 1, 1:].cpu().numpy()
    num_patches = int(math.sqrt(len(attn_from_query)))

    # Query position
    query_row = query_idx // num_patches
    query_col = query_idx % num_patches

    # Compute distance from query for each patch
    distances = []
    attn_weights = []

    for i in range(len(attn_from_query)):
        patch_row = i // num_patches
        patch_col = i % num_patches

        dist = math.sqrt((patch_row - query_row)**2 + (patch_col - query_col)**2)
        distances.append(dist)
        attn_weights.append(attn_from_query[i])

    distances = np.array(distances)
    attn_weights = np.array(attn_weights)

    # Compute average attention vs distance
    max_dist = int(distances.max()) + 1
    avg_attn_by_dist = []

    for d in range(max_dist):
        mask = (distances >= d) & (distances < d + 1)
        if mask.any():
            avg_attn_by_dist.append(attn_weights[mask].mean())
        else:
            avg_attn_by_dist.append(0.0)

    # Compute long-range attention ratio (attention to patches >3 patches away)
    long_range_mask = distances > 3
    long_range_attn = attn_weights[long_range_mask].sum() if long_range_mask.any() else 0.0

    # Local attention (within 1 patch)
    local_mask = distances <= 1
    local_attn = attn_weights[local_mask].sum()

    return {
        "long_range_ratio": float(long_range_attn),
        "local_ratio": float(local_attn),
        "avg_attention_by_distance": avg_attn_by_dist,
    }


def compute_embedding_statistics(embeddings: torch.Tensor, query_idx: int) -> dict:
    """Compute statistics about embedding similarity patterns."""
    # Skip CLS token
    patch_embeddings = embeddings[1:]
    query_embed = patch_embeddings[query_idx].unsqueeze(0)

    # Compute similarities
    similarities = (query_embed @ patch_embeddings.T).squeeze(0).cpu().numpy()
    num_patches = int(math.sqrt(len(similarities)))

    # Query position
    query_row = query_idx // num_patches
    query_col = query_idx % num_patches

    # Compute distance-based similarity
    distances = []
    sims = []

    for i in range(len(similarities)):
        patch_row = i // num_patches
        patch_col = i % num_patches

        dist = math.sqrt((patch_row - query_row)**2 + (patch_col - query_col)**2)
        distances.append(dist)
        sims.append(similarities[i])

    distances = np.array(distances)
    sims = np.array(sims)

    # Average similarity by distance
    max_dist = int(distances.max()) + 1
    avg_sim_by_dist = []

    for d in range(max_dist):
        mask = (distances >= d) & (distances < d + 1)
        if mask.any():
            avg_sim_by_dist.append(sims[mask].mean())
        else:
            avg_sim_by_dist.append(0.0)

    # High similarity ratio (sim > 0.7, excluding self)
    high_sim_mask = (sims > 0.7) & (distances > 0)
    high_sim_ratio = high_sim_mask.sum() / len(sims)

    return {
        "high_similarity_ratio": float(high_sim_ratio),
        "avg_similarity_by_distance": avg_sim_by_dist,
        "mean_similarity": float(sims[distances > 0].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze CLUE attention and embeddings")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--num_images", type=int, default=20, help="Number of images to analyze")
    parser.add_argument("--output_dir", type=str, default="outputs/attention_analysis")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset", type=str, default="imagenet-1k", choices=["tiny-imagenet", "imagenet-1k"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, args.device)
    config = model.config

    print(f"Loading dataset {args.dataset}...")
    if args.dataset == "tiny-imagenet":
        dataset = load_dataset("zh-plus/tiny-imagenet", split="valid")
    elif args.dataset == "imagenet-1k":
        import glob
        parquet_pattern = "/mnt/storage8tb/Datasets/imagenet-1k/test-*.parquet"
        parquet_files = sorted(glob.glob(parquet_pattern))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found at: {parquet_pattern}")
        print(f"Loading ImageNet from {len(parquet_files)} parquet file(s)")
        dataset = load_dataset("parquet", data_files=parquet_files, split="train")
        print(f"Loaded {len(dataset)} images")

    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.CenterCrop(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    num_patches_per_dim = config.image_size // config.patch_size
    num_patches = num_patches_per_dim ** 2

    # Select interesting query positions (center, off-center regions)
    query_positions = [
        num_patches // 2,  # Center
        num_patches_per_dim // 4 * num_patches_per_dim + num_patches_per_dim // 4,  # Top-left quadrant
        num_patches_per_dim // 4 * num_patches_per_dim + 3 * num_patches_per_dim // 4,  # Top-right quadrant
    ]

    all_attn_stats = []
    all_embed_stats = []

    print(f"Analyzing {args.num_images} images with {len(query_positions)} query positions each...")

    for img_idx, item in enumerate(dataset):
        if img_idx >= args.num_images:
            break

        img = item["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Transform for model
        image_tensor = transform(img).to(args.device)

        # Numpy for visualization
        img_resized = img.resize((config.image_size, config.image_size))
        image_np = np.array(img_resized) / 255.0

        # Get attention and embeddings
        attention, embeddings = get_attention_and_embeddings(model, image_tensor)

        # Analyze each query position
        for q_idx, query_pos in enumerate(query_positions):
            # Visualize attention
            attn_output = output_dir / f"attention_img{img_idx:03d}_query{q_idx}.png"
            visualize_attention_map(image_np, attention, query_pos, config.patch_size, attn_output)

            # Visualize embeddings
            embed_output = output_dir / f"embedding_img{img_idx:03d}_query{q_idx}.png"
            visualize_embedding_similarity(image_np, embeddings, query_pos, config.patch_size, embed_output)

            # Compute statistics
            attn_stats = compute_attention_statistics(attention, query_pos)
            embed_stats = compute_embedding_statistics(embeddings, query_pos)

            all_attn_stats.append(attn_stats)
            all_embed_stats.append(embed_stats)

        if (img_idx + 1) % 5 == 0:
            print(f"  Processed {img_idx + 1}/{args.num_images} images")

    # Aggregate statistics
    print("\n" + "=" * 60)
    print("ATTENTION MAP ANALYSIS")
    print("=" * 60)

    avg_long_range = np.mean([s["long_range_ratio"] for s in all_attn_stats])
    avg_local = np.mean([s["local_ratio"] for s in all_attn_stats])

    print(f"Average long-range attention (>3 patches away): {avg_long_range:.3f}")
    print(f"Average local attention (≤1 patch away):        {avg_local:.3f}")
    print(f"Long-range / Local ratio:                       {avg_long_range / (avg_local + 1e-8):.2f}x")

    if avg_long_range > 0.3:
        print("\n✓ LONG-RANGE: Attention spans across image (not purely local)")
    else:
        print("\n✗ LOCAL: Attention is mostly local")

    print("\n" + "=" * 60)
    print("EMBEDDING SIMILARITY ANALYSIS")
    print("=" * 60)

    avg_high_sim = np.mean([s["high_similarity_ratio"] for s in all_embed_stats])
    avg_mean_sim = np.mean([s["mean_similarity"] for s in all_embed_stats])

    print(f"Patches with high similarity (>0.7):  {avg_high_sim:.1%}")
    print(f"Average similarity to other patches:  {avg_mean_sim:.3f}")

    if avg_high_sim > 0.2:
        print("\n✓ OBJECT-CENTRIC: High similarity to semantically related patches")
    else:
        print("\n✗ LOW SIMILARITY: Embeddings are mostly distinct")

    # Save summary
    with open(output_dir / "summary.txt", "w") as f:
        f.write("CLUE Attention & Embedding Analysis\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Images analyzed: {args.num_images}\n")
        f.write(f"Query positions per image: {len(query_positions)}\n\n")

        f.write("ATTENTION STATISTICS:\n")
        f.write(f"  Long-range attention: {avg_long_range:.3f}\n")
        f.write(f"  Local attention: {avg_local:.3f}\n")
        f.write(f"  Long-range/Local ratio: {avg_long_range / (avg_local + 1e-8):.2f}x\n\n")

        f.write("EMBEDDING STATISTICS:\n")
        f.write(f"  High similarity ratio: {avg_high_sim:.1%}\n")
        f.write(f"  Mean similarity: {avg_mean_sim:.3f}\n")

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
