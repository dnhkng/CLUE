#!/usr/bin/env python3
"""Visualization script for CLUE: Attention, Embeddings, and Uncertainty."""

import argparse
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torchvision import transforms

from clue import CLUEModel


def load_model(checkpoint_path: str, device: str = "cuda") -> CLUEModel:
    """Load trained model from checkpoint."""
    model = CLUEModel.load_from_checkpoint(checkpoint_path, map_location=device, weights_only=False)
    model.eval()
    model.to(device)
    return model

def tokens_to_grid(values: torch.Tensor, grid_h: int, grid_w: int, skip_cls: bool = True) -> np.ndarray:
    """
    Reshape token values to grid for visualization.
    values: [T] or [T-1] tensor
    """
    if skip_cls and len(values) == grid_h * grid_w + 1:
        values = values[1:]  # Remove CLS token
    
    return values.reshape(grid_h, grid_w).cpu().numpy()

def compute_embedding_similarity(pred_embed: torch.Tensor, target_embeds: torch.Tensor) -> torch.Tensor:
    """
    pred_embed: [D] predicted embedding for query patch
    target_embeds: [T, D] all input patch embeddings
    returns: [T] cosine similarities
    """
    pred = F.normalize(pred_embed, dim=-1)
    targets = F.normalize(target_embeds, dim=-1)
    return (targets @ pred)  # [T]

def visualize_sample(
    model: CLUEModel,
    image: torch.Tensor,
    image_np: np.ndarray,
    output_path: Path,
    query_row: int = None,
    query_col: int = None,
):
    """Generate 4-panel visualization for a single sample."""
    device = image.device
    num_patches_h = image.shape[1] // model.config.patch_size
    num_patches_w = image.shape[2] // model.config.patch_size
    num_patches = num_patches_h * num_patches_w
    
    # 1. Select query patch
    if query_row is None:
        query_row = num_patches_h // 2
    if query_col is None:
        query_col = num_patches_w // 2
    
    query_idx = query_row * num_patches_w + query_col
    # Adjust for CLS token if needed (usually index + 1)
    query_token_idx = query_idx + 1

    # 2. Prepare mask (mask ONLY the query patch for this visualization, or standard random masking?)
    # The plan says "Mask that patch (and others per our mask_ratio)"
    # But for "Embedding Similarity", we want the predicted embedding for THAT patch.
    # Let's create a custom mask with the query patch masked, plus some random others to simulate real conditions.
    mask = model.create_random_mask(1, num_patches)
    mask[0, query_idx] = True # Ensure query is masked
    
    # 3. Forward pass
    with torch.no_grad():
        outputs = model(image.unsqueeze(0), mask, output_attentions=True)
    
    # 4. Extract data
    
    # Attention Map
    # Average across layers and heads
    attentions = outputs["attentions"] # List of [B, heads, T, T]
    # Stack layers: [L, B, heads, T, T] -> [L, heads, T, T] (B=1)
    attn_stack = torch.stack(attentions).squeeze(1) 
    # Average across layers and heads: [T, T]
    attn_avg = attn_stack.mean(dim=(0, 1))
    # Get attention FROM query token TO all other tokens
    attn_map = attn_avg[query_token_idx] # [T]

    # Debug info
    self_attn_val = attn_map[query_token_idx].item()
    # Exclude self-attention from max calculation
    attn_no_self = attn_map.clone()
    attn_no_self[query_token_idx] = -float('inf')
    max_attn_val = attn_no_self.max().item()
    print(f"  Query Patch ({query_row}, {query_col}): Self-attn={self_attn_val:.4f}, Max-attn={max_attn_val:.4f}")

    # Remove CLS token first, then mask out self-attention in the grid
    attn_map = attn_map[1:]  # Remove CLS token: [T] -> [T-1]
    # Now query_idx is the correct position (no CLS offset)
    attn_map[query_idx] = float('nan')  # Mask self-attention so it shows as white/missing

    # Embedding Similarity
    # Get predicted embedding for query patch
    # pred_embed is [B, T, D]. We need [0, query_token_idx, :]
    # Wait, pred_embed includes CLS? Check model code.
    # In model.py:
    # x = torch.cat([cls_tokens, x], dim=1) ... pred_embed = self.embed_head(x)
    # So yes, index 0 is CLS. query_token_idx is correct.
    pred_query_embed = outputs["pred_embed"][0, query_token_idx]
    
    # Get target embeddings for ALL patches (unmasked context)
    # We should use the targets from the model output which are the clean embeddings
    target_all_embeds = outputs["target_embed"][0] # [T, D]
    
    sim_map = compute_embedding_similarity(pred_query_embed, target_all_embeds)
    
    # Uncertainty Map
    # log_var is [B, T, 1].
    log_var_map = outputs["log_var"][0, :, 0] # [T]
    
    # 5. Visualization
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    
    # Panel 1: Original Image with Query Patch
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title("Query Patch (Red Box)")
    axes[0, 0].axis("off")
    
    # Draw red box
    patch_size = model.config.patch_size
    rect = plt.Rectangle(
        (query_col * patch_size, query_row * patch_size),
        patch_size, patch_size,
        linewidth=2, edgecolor='r', facecolor='none'
    )
    axes[0, 0].add_patch(rect)
    
    # Panel 2: Attention Map (CLS already removed, self-attention masked as NaN)
    attn_grid = tokens_to_grid(attn_map, num_patches_h, num_patches_w, skip_cls=False)
    im2 = axes[0, 1].imshow(attn_grid, cmap="viridis")
    axes[0, 1].set_title("Attention Map (excl. self)")
    axes[0, 1].axis("off")
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)
    
    # Panel 3: Embedding Similarity
    sim_grid = tokens_to_grid(sim_map, num_patches_h, num_patches_w, skip_cls=True)
    im3 = axes[1, 0].imshow(sim_grid, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, 0].set_title("Embedding Similarity")
    axes[1, 0].axis("off")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)
    
    # Panel 4: Uncertainty Map
    unc_grid = tokens_to_grid(log_var_map, num_patches_h, num_patches_w, skip_cls=True)
    im4 = axes[1, 1].imshow(unc_grid, cmap="hot")
    axes[1, 1].set_title("Uncertainty (Log Var)")
    axes[1, 1].axis("off")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Visualize CLUE model outputs")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--num_images", type=int, default=10, help="Number of images to visualize")
    parser.add_argument("--output_dir", type=str, default="outputs/visualizations", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--dataset", type=str, default="imagenet-1k", choices=["tiny-imagenet", "imagenet-1k"], help="Dataset to use")
    parser.add_argument("--query_row", type=int, default=None, help="Query patch row index")
    parser.add_argument("--query_col", type=int, default=None, help="Query patch column index")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, args.device)
    config = model.config

    print(f"Loading dataset {args.dataset}...")
    if args.dataset == "tiny-imagenet":
        try:
            dataset = load_dataset("zh-plus/tiny-imagenet", split="valid")
        except:
            print("Could not load tiny-imagenet, falling back to dummy data if needed (not implemented)")
            return
    elif args.dataset == "imagenet-1k":
        try:
            # Use streaming for ImageNet
            dataset = load_dataset("imagenet-1k", split="validation", streaming=True, trust_remote_code=True)
        except Exception as e:
            print(f"Could not load imagenet-1k: {e}")
            return

    transform = transforms.Compose([
        transforms.Resize((config.image_size, config.image_size)), # Force resize
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"Generating visualizations for {args.num_images} images...")
    
    # Use iterator loop to handle both Map-style and Iterable-style (streaming) datasets
    for idx, item in enumerate(dataset):
        if idx >= args.num_images:
            break
            
        img = item["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Transform for model
        image_tensor = transform(img).to(args.device)

        # Numpy for visualization
        img_resized = img.resize((config.image_size, config.image_size))
        image_np = np.array(img_resized)

        output_path = output_dir / f"viz_{idx:04d}.png"
        
        visualize_sample(
            model, 
            image_tensor, 
            image_np, 
            output_path, 
            query_row=args.query_row, 
            query_col=args.query_col
        )
        
        if (idx + 1) % 5 == 0:
            print(f"  Processed {idx + 1}/{args.num_images}")

    print(f"\nVisualizations saved to {output_dir}")


if __name__ == "__main__":
    main()
