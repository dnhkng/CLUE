import torch
from torch.utils.data import DataLoader
import lightning as L
from datasets import load_dataset
from torchvision import transforms


class TinyImageNetDataModule(L.LightningDataModule):
    """DataModule for Tiny ImageNet dataset."""

    def __init__(
        self,
        image_size: int = 64,
        batch_size: int = 256,
        num_workers: int = 8,
    ):
        super().__init__()
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers

        # ImageNet normalization
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        self.train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

        self.val_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

    def setup(self, stage: str = None):
        dataset = load_dataset("zh-plus/tiny-imagenet")
        self.train_dataset = dataset["train"]
        self.val_dataset = dataset["valid"]
        # Use a subset of valid for testing (first 1000)
        self.test_dataset = dataset["valid"].select(range(1000))

    def _collate_fn(self, batch, transform):
        images = []
        for item in batch:
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            images.append(transform(img))
        return {"pixel_values": torch.stack(images)}

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: self._collate_fn(b, self.train_transform),
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: self._collate_fn(b, self.val_transform),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: self._collate_fn(b, self.val_transform),
        )


class ImageNetDataModule(L.LightningDataModule):
    """DataModule for ImageNet-1k dataset (streaming)."""

    def __init__(
        self,
        image_size: int = 224,
        batch_size: int = 128,
        num_workers: int = 8,
    ):
        super().__init__()
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers

        # ImageNet normalization
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        self.train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

        # Standard eval transform: resize to 256, then center crop
        self.val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

    def setup(self, stage: str = None):
        # Load from local parquet files (support multiple files with glob pattern)
        import glob

        parquet_pattern = "/mnt/storage8tb/Datasets/imagenet-1k/test-*.parquet"
        parquet_files = sorted(glob.glob(parquet_pattern))

        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found matching pattern: {parquet_pattern}")

        print(f"Loading ImageNet from {len(parquet_files)} parquet file(s):")
        for f in parquet_files:
            print(f"  - {f}")

        dataset = load_dataset("parquet", data_files=parquet_files, split="train")

        print(f"Loaded {len(dataset)} images total")

        # Split into train/val/test (80/15/5 split)
        total = len(dataset)
        train_size = int(0.8 * total)
        val_size = int(0.15 * total)

        self.train_dataset = dataset.select(range(train_size))
        self.val_dataset = dataset.select(range(train_size, train_size + val_size))
        self.test_dataset = dataset.select(range(train_size + val_size, total))

        print(f"Split: {len(self.train_dataset)} train, {len(self.val_dataset)} val, {len(self.test_dataset)} test")

    def _collate_fn(self, batch, transform):
        images = []
        for item in batch:
            img = item["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            images.append(transform(img))
        return {"pixel_values": torch.stack(images)}

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: self._collate_fn(b, self.train_transform),
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: self._collate_fn(b, self.val_transform),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: self._collate_fn(b, self.val_transform),
        )
