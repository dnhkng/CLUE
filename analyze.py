#!/usr/bin/env python3
"""Analysis script for CLUE: Compare learned uncertainty to baselines."""

import argparse
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from datasets import load_dataset
from torchvision import transforms

from clue import CLUEModel


def load_model(checkpoint_path: str, device: str = "cuda") -> CLUEModel:
    """Load trained model from checkpoint."""
    model = CLUEModel.load_from_checkpoint(checkpoint_path, weights_only = False, map_location=device)
    model.eval()
    model.to(device)
    return model


def get_uncertainty_map(model: CLUEModel, image: torch.Tensor) -> np.ndarray:
    """Extract uncertainty map from model."""
    with torch.no_grad():
        log_var = model.forward_for_analysis(image.unsqueeze(0))
        # Convert log variance to variance
        variance = torch.exp(log_var)
        uncertainty = variance[0].cpu().numpy()  # [num_patches]

    # Reshape to 2D grid
    num_patches = int(math.sqrt(len(uncertainty)))
    return uncertainty.reshape(num_patches, num_patches)


def compute_sobel_baseline(image: np.ndarray, patch_size: int) -> np.ndarray:
    """Compute Sobel edge magnitude per patch."""
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image * 255).astype(np.uint8)

    # Compute Sobel gradients
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)

    # Average per patch
    h, w = gray.shape
    num_patches_h = h // patch_size
    num_patches_w = w // patch_size

    result = np.zeros((num_patches_h, num_patches_w))
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            patch = magnitude[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size]
            result[i, j] = patch.mean()

    return result


def compute_variance_baseline(image: np.ndarray, patch_size: int) -> np.ndarray:
    """Compute local variance per patch."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(float)
    else:
        gray = image

    h, w = gray.shape[:2] if len(gray.shape) > 1 else gray.shape
    num_patches_h = h // patch_size
    num_patches_w = w // patch_size

    result = np.zeros((num_patches_h, num_patches_w))
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            patch = gray[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size]
            result[i, j] = patch.var()

    return result


def compute_entropy_baseline(image: np.ndarray, patch_size: int) -> np.ndarray:
    """Compute histogram entropy per patch."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image * 255).astype(np.uint8)

    h, w = gray.shape
    num_patches_h = h // patch_size
    num_patches_w = w // patch_size

    result = np.zeros((num_patches_h, num_patches_w))
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            patch = gray[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size]
            hist, _ = np.histogram(patch.flatten(), bins=16, range=(0, 256))
            hist = hist / hist.sum()
            hist = hist[hist > 0]  # Remove zeros for log
            entropy = -np.sum(hist * np.log2(hist))
            result[i, j] = entropy

    return result


def analyze_image(
    model: CLUEModel,
    image: torch.Tensor,
    image_np: np.ndarray,
    patch_size: int,
    output_dir: Path,
    idx: int,
):
    """Analyze a single image and generate visualizations."""
    # Get learned uncertainty
    uncertainty = get_uncertainty_map(model, image)

    # Compute baselines
    sobel = compute_sobel_baseline(image_np, patch_size)
    variance = compute_variance_baseline(image_np, patch_size)
    entropy = compute_entropy_baseline(image_np, patch_size)

    # Flatten for correlation
    unc_flat = uncertainty.flatten()
    sobel_flat = sobel.flatten()
    var_flat = variance.flatten()
    ent_flat = entropy.flatten()

    # Compute correlations
    corr_sobel, _ = spearmanr(unc_flat, sobel_flat)
    corr_var, _ = spearmanr(unc_flat, var_flat)
    corr_ent, _ = spearmanr(unc_flat, ent_flat)

    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # Original image
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    # Learned uncertainty
    im = axes[0, 1].imshow(uncertainty, cmap="hot")
    axes[0, 1].set_title("CLUE Uncertainty (Variance)")
    axes[0, 1].axis("off")
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046)

    # Overlay
    axes[0, 2].imshow(image_np, alpha=0.7)
    axes[0, 2].imshow(
        cv2.resize(uncertainty, (image_np.shape[1], image_np.shape[0])),
        cmap="hot",
        alpha=0.3,
    )
    axes[0, 2].set_title("Overlay")
    axes[0, 2].axis("off")

    # Baselines
    axes[1, 0].imshow(sobel, cmap="hot")
    axes[1, 0].set_title(f"Sobel (r={corr_sobel:.2f})")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(variance, cmap="hot")
    axes[1, 1].set_title(f"Variance (r={corr_var:.2f})")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(entropy, cmap="hot")
    axes[1, 2].set_title(f"Entropy (r={corr_ent:.2f})")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / f"analysis_{idx:04d}.png", dpi=150)
    plt.close()

    return {
        "corr_sobel": corr_sobel,
        "corr_variance": corr_var,
        "corr_entropy": corr_ent,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze CLUE uncertainty maps")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--num_images", type=int, default=50, help="Number of images to analyze")
    parser.add_argument("--output_dir", type=str, default="outputs/analysis")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset", type=str, default="tiny-imagenet", choices=["tiny-imagenet", "imagenet-1k"], help="Dataset to use")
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
            print("Could not load tiny-imagenet")
            return
    elif args.dataset == "imagenet-1k":
        try:
            # Load from local parquet files
            import glob
            parquet_pattern = "/mnt/storage8tb/Datasets/imagenet-1k/test-*.parquet"
            parquet_files = sorted(glob.glob(parquet_pattern))

            if not parquet_files:
                raise FileNotFoundError(f"No parquet files found at: {parquet_pattern}")

            print(f"Loading ImageNet from {len(parquet_files)} parquet file(s)")
            dataset = load_dataset("parquet", data_files=parquet_files, split="train")
            print(f"Loaded {len(dataset)} images")
        except Exception as e:
            print(f"Could not load imagenet-1k: {e}")
            return

    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.CenterCrop(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    all_correlations = {"sobel": [], "variance": [], "entropy": []}

    print(f"Analyzing {args.num_images} images...")
    
    for idx, item in enumerate(dataset):
        if idx >= args.num_images:
            break
            
        img = item["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Transform for model
        image_tensor = transform(img).to(args.device)

        # Numpy for baselines
        img_resized = img.resize((config.image_size, config.image_size))
        image_np = np.array(img_resized) / 255.0

        correlations = analyze_image(
            model, image_tensor, image_np, config.patch_size, output_dir, idx
        )

        all_correlations["sobel"].append(correlations["corr_sobel"])
        all_correlations["variance"].append(correlations["corr_variance"])
        all_correlations["entropy"].append(correlations["corr_entropy"])

        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{args.num_images}")

    # Summary statistics
    print("\n" + "=" * 50)
    print("CLUE UNCERTAINTY ANALYSIS")
    print("=" * 50)
    print(f"Uncertainty vs Sobel:    {np.mean(all_correlations['sobel']):.3f} +/- {np.std(all_correlations['sobel']):.3f}")
    print(f"Uncertainty vs Variance: {np.mean(all_correlations['variance']):.3f} +/- {np.std(all_correlations['variance']):.3f}")
    print(f"Uncertainty vs Entropy:  {np.mean(all_correlations['entropy']):.3f} +/- {np.std(all_correlations['entropy']):.3f}")
    print("=" * 50)

    # Interpretation
    avg_corr = np.mean([
        np.mean(all_correlations["sobel"]),
        np.mean(all_correlations["variance"]),
        np.mean(all_correlations["entropy"]),
    ])

    if avg_corr > 0.7:
        print("\nVERDICT: High correlation with baselines - uncertainty may just be edge detection")
    elif avg_corr > 0.4:
        print("\nVERDICT: Moderate correlation - uncertainty captures some unique information")
    else:
        print("\nVERDICT: Low correlation - uncertainty captures something different from baselines!")

    # Save summary
    with open(output_dir / "summary.txt", "w") as f:
        f.write("CLUE Uncertainty Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Images analyzed: {args.num_images}\n\n")
        f.write("Correlations (Spearman):\n")
        f.write(f"  Sobel:    {np.mean(all_correlations['sobel']):.3f} +/- {np.std(all_correlations['sobel']):.3f}\n")
        f.write(f"  Variance: {np.mean(all_correlations['variance']):.3f} +/- {np.std(all_correlations['variance']):.3f}\n")
        f.write(f"  Entropy:  {np.mean(all_correlations['entropy']):.3f} +/- {np.std(all_correlations['entropy']):.3f}\n")

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
