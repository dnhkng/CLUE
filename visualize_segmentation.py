#!/usr/bin/env python3
"""Test semantic segmentation hypothesis: Do uncertainty maps segment objects?"""

import argparse
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from clue import CLUEModel, ImageNetDataModule


def visualize_semantic_masks(checkpoint_path: str, num_images: int = 5, output_path: str = "outputs/semantic_segmentation_proof.png"):
    """
    Test if learned uncertainty produces semantic object masks.

    Key hypothesis: If uncertainty is truly semantic, thresholding it should
    produce object-like regions, NOT just edges or texture boundaries.
    """
    # Load model
    print(f"Loading model from {checkpoint_path}...")
    model = CLUEModel.load_from_checkpoint(checkpoint_path, map_location="cuda", weights_only=False)
    model.eval()
    model.cuda()

    # Load data
    print("Loading ImageNet validation data...")
    dm = ImageNetDataModule(
        image_size=model.config.image_size,
        batch_size=num_images,
        num_workers=4
    )
    dm.setup()

    # Get a batch
    batch = next(iter(dm.val_dataloader()))
    images = batch["pixel_values"].cuda()

    # Forward pass with NO masking to get uncertainty for all patches
    print(f"Running inference on {num_images} images...")
    with torch.no_grad():
        B, C, H, W = images.shape
        patch_size = model.config.patch_size
        h_patches = H // patch_size
        w_patches = W // patch_size
        num_patches = h_patches * w_patches

        # Create a mask with all patches visible (all False)
        no_mask = torch.zeros((B, num_patches), dtype=torch.bool, device=images.device)

        outputs = model(images, mask=no_mask)
        log_var = outputs["log_var"][:, 1:, 0]  # Skip CLS token, get [B, T]

    # Convert log_var to variance (uncertainty)
    uncertainty = torch.exp(log_var)

    # Reshape to image grid
    uncertainty_map = uncertainty.reshape(B, h_patches, w_patches).cpu().numpy()

    # Prepare images for display
    images_np = images.permute(0, 2, 3, 1).cpu().numpy()
    images_np = (images_np - images_np.min()) / (images_np.max() - images_np.min() + 1e-8)

    # Plot
    print(f"Creating visualization with {num_images} samples...")
    fig, axes = plt.subplots(num_images, 4, figsize=(16, 4*num_images))

    for i in range(num_images):
        # 1. Original Image
        axes[i, 0].imshow(images_np[i])
        axes[i, 0].set_title("Original Image", fontsize=12, fontweight='bold')
        axes[i, 0].axis('off')

        # 2. Uncertainty Heatmap
        u_map = uncertainty_map[i]
        im2 = axes[i, 1].imshow(u_map, cmap='inferno')
        axes[i, 1].set_title("Uncertainty Field (log σ²)", fontsize=12, fontweight='bold')
        axes[i, 1].axis('off')
        plt.colorbar(im2, ax=axes[i, 1], fraction=0.046)

        # 3. High Uncertainty Mask (75th percentile)
        thresh_75 = np.percentile(u_map, 75)
        mask_75 = u_map > thresh_75
        axes[i, 2].imshow(mask_75, cmap='binary')
        axes[i, 2].set_title(f"High Uncertainty (>75th %ile)", fontsize=12, fontweight='bold')
        axes[i, 2].axis('off')

        # 4. Extreme Uncertainty Mask (90th percentile)
        thresh_90 = np.percentile(u_map, 90)
        mask_90 = u_map > thresh_90
        axes[i, 3].imshow(mask_90, cmap='binary')
        axes[i, 3].set_title(f"Extreme Uncertainty (>90th %ile)", fontsize=12, fontweight='bold')
        axes[i, 3].axis('off')

        # Print statistics
        print(f"  Image {i}: Uncertainty range [{u_map.min():.3f}, {u_map.max():.3f}], "
              f"75%={thresh_75:.3f}, 90%={thresh_90:.3f}")

    plt.suptitle(
        "Semantic Segmentation Test: Do Uncertainty Maps Capture Object Boundaries?\n"
        "Expected: Object-centric regions, NOT just edges or texture boundaries",
        fontsize=14, fontweight='bold', y=0.995
    )
    plt.tight_layout()

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved semantic segmentation proof to {output_path}")

    # Analysis guidance
    print("\n" + "="*80)
    print("INTERPRETATION GUIDE:")
    print("="*80)
    print("✓ STRONG hypothesis: Masks highlight entire objects or semantic parts")
    print("  (e.g., dog's face, person's torso, wheel of car)")
    print()
    print("✗ WEAK hypothesis: Masks just show edges or texture boundaries")
    print("  (looks like Canny edge detector)")
    print()
    print("? MIXED: Some semantic structure but also many edges")
    print("  (suggests model is learning both)")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Test semantic segmentation hypothesis")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--num_images", type=int, default=5, help="Number of images to visualize")
    parser.add_argument("--output", type=str, default="outputs/semantic_segmentation_proof.png", help="Output path")

    args = parser.parse_args()

    visualize_semantic_masks(args.checkpoint, args.num_images, args.output)


if __name__ == "__main__":
    main()
