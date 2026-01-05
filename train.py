#!/usr/bin/env python3
"""Training script for CLUE."""

import argparse
import os
from pathlib import Path

import torch
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger

from clue import CLUEConfig, CLUEModel, TinyImageNetDataModule, ImageNetDataModule


def parse_args():
    parser = argparse.ArgumentParser(description="Train CLUE on Tiny ImageNet or ImageNet-1k")

    # Dataset
    parser.add_argument("--dataset", type=str, default="tiny-imagenet", choices=["tiny-imagenet", "imagenet-1k"])

    # Model Presets
    parser.add_argument("--size", type=str, default="small", choices=["small", "base", "large"])

    # Model Overrides
    parser.add_argument("--hidden_size", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--mask_ratio", type=float, default=0.5)

    # Training
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--warmup_epochs", type=int, default=10)

    # Data
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)

    # Hardware
    parser.add_argument("--precision", type=str, default="bf16-mixed")
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--devices", type=int, default=-1)

    # Logging
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--exp_name", type=str, default="clue")

    # Debugging
    parser.add_argument("--limit_train_batches", type=int, default=None, help="Limit number of training batches per epoch (int)")
    parser.add_argument("--limit_val_batches", type=int, default=None, help="Limit number of validation batches per epoch (int)")

    return parser.parse_args()


def main():
    args = parse_args()
    
    # Optimize for GH200 Tensor Cores
    torch.set_float32_matmul_precision('high')

    # Adjust defaults for ImageNet if not specified
    # Default image_size is 64 in argparse
    if args.dataset == "imagenet-1k" and args.image_size == 64:
        args.image_size = 224
        print(f"Warning: ImageNet-1k selected with default image_size 64. Auto-setting image_size to {args.image_size}.")

    if args.size == "base":
        config = CLUEConfig.base()
    elif args.size == "large":
        config = CLUEConfig.large()
    else:
        config = CLUEConfig()

    # Apply overrides if provided
    if args.hidden_size is not None: config.hidden_size = args.hidden_size
    if args.num_layers is not None: config.num_hidden_layers = args.num_layers
    if args.num_heads is not None: config.num_attention_heads = args.num_heads
    if args.patch_size is not None: config.patch_size = args.patch_size
    if args.image_size is not None: config.image_size = args.image_size
    config.mask_ratio = args.mask_ratio

    print(f"Model config: {args.size} variant")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Layers: {config.num_hidden_layers}")
    print(f"  Heads: {config.num_attention_heads}")
    print(f"  Patch size: {config.patch_size}")
    print(f"  Image size: {config.image_size}")

    model = CLUEModel(
        config=config,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.max_epochs,
    )

    if args.dataset == "tiny-imagenet":
        datamodule = TinyImageNetDataModule(
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    elif args.dataset == "imagenet-1k":
        datamodule = ImageNetDataModule(
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # Check for resume checkpoint
    ckpt_path = None
    last_ckpt = Path(args.output_dir) / "checkpoints" / "last.ckpt"
    if last_ckpt.exists():
        ckpt_path = str(last_ckpt)
        print(f"Resuming training from {ckpt_path}")

    callbacks = [
        ModelCheckpoint(
            dirpath=f"{args.output_dir}/checkpoints",
            filename="clue-{epoch:02d}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val/loss",
            patience=3,
            mode="min",
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    logger = TensorBoardLogger(
        save_dir=args.output_dir,
        name=args.exp_name,
    )

    # Always validate at end of epoch for simplicity
    val_check_interval = 1.0

    # Use sanity check for all datasets
    num_sanity_steps = 2

    trainer_kwargs = {
        "max_epochs": args.max_epochs,
        "accelerator": args.accelerator,
        "devices": args.devices,
        "precision": args.precision,
        "callbacks": callbacks,
        "logger": logger,
        "log_every_n_steps": 10,  # Reduced for debugging visibility
        "val_check_interval": val_check_interval,
        "num_sanity_val_steps": num_sanity_steps,
        "gradient_clip_val": 1.0,  # Prevent gradient explosions
    }
    
    if args.limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = args.limit_train_batches
    if args.limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = args.limit_val_batches

    trainer = L.Trainer(**trainer_kwargs)
    
    # If resuming, fit will load state
    trainer.fit(model, datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
