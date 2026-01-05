#!/usr/bin/env python3
"""Download ImageNet-1k dataset locally."""

from datasets import load_dataset
from pathlib import Path

print("Downloading ImageNet-1k dataset...")
print("This may take a while depending on your internet connection.")
print()

# Download train split
print("Downloading train split...")
train_dataset = load_dataset("imagenet-1k", split="train", cache_dir="./data/imagenet-1k")
print(f"Train dataset size: {len(train_dataset)} examples")
print()

# Download validation split
print("Downloading validation split...")
val_dataset = load_dataset("imagenet-1k", split="validation", cache_dir="./data/imagenet-1k")
print(f"Validation dataset size: {len(val_dataset)} examples")
print()

print("Download complete!")
print(f"Dataset cached in: ./data/imagenet-1k")
