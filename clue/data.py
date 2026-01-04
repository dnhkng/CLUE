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
