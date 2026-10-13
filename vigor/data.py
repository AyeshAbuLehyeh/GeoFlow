"""VIGOR dataset loading utilities for GeoFlow."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ROOT_DIR = "/gpfs2/scratch/xzhang31/VIGOR"

SPLIT_DIR = "splits"
CORRECTED_SPLIT_DIR = "splits__corrected"
SATMAP_DIR = "satellite"
GRDIMAGE_DIR = "panorama"

SAT_ORI_SIZE = 640
SAT_SIZE = 512
GRD_IMG_H = 256
GRD_IMG_W = 1024
NUM_WORKERS = 8

CITY_METER_PER_PIXEL = {
    "NewYork": 0.113248,
    "Seattle": 0.100817,
    "SanFrancisco": 0.118141,
    "Chicago": 0.111262,
}

AREA_CITIES = {
    "same": {"train": ["NewYork", "Seattle", "SanFrancisco", "Chicago"], "test": ["NewYork", "Seattle", "SanFrancisco", "Chicago"]},
    "cross": {"train": ["NewYork", "Seattle"], "test": ["SanFrancisco", "Chicago"]},
}

LABEL_FILES = {
    "same": {"train": "same_area_balanced_train", "test": "same_area_balanced_test"},
    "cross": {"train": "pano_label_balanced", "test": "pano_label_balanced"},
}


def _build_transform(size: Tuple[int, int], augment: bool) -> transforms.Compose:
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    transforms_list = [transforms.Resize(size=size)]
    if augment:
        transforms_list.extend(
            [
                transforms.ColorJitter(0.3, 0.3, 0.3),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomPosterize(p=0.2, bits=4),
                transforms.GaussianBlur(kernel_size=(1, 5), sigma=(0.1, 5)),
            ]
        )
    transforms_list.extend([transforms.ToTensor(), transforms.Normalize(mean=imagenet_mean, std=imagenet_std)])
    return transforms.Compose(transforms_list)


def _load_rgb_image(path: str, transform) -> torch.Tensor:
    with Image.open(path, "r") as image:
        return transform(image.convert("RGB"))


def _label_path(root: str, city: str, area: str, split: str, corrected_labels: bool) -> str:
    name = LABEL_FILES[area][split]
    if corrected_labels:
        return os.path.join(root, CORRECTED_SPLIT_DIR, city, f"{name}__corrected.txt")
    return os.path.join(root, SPLIT_DIR, city, f"{name}.txt")


class VIGORDataset(Dataset):
    """VIGOR panorama / positive satellite pairs with known orientation."""

    def __init__(
        self,
        root: str = ROOT_DIR,
        area: str = "same",
        split: str = "train",
        sat_size: int = SAT_SIZE,
        grd_size: Tuple[int, int] = (GRD_IMG_H, GRD_IMG_W),
        use_augmentation: bool = False,
        corrected_labels: bool = False,
    ):
        if area not in AREA_CITIES:
            raise ValueError(f"area must be one of {sorted(AREA_CITIES)}, got '{area}'.")
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got '{split}'.")

        self.root = root
        self.area = area
        self.split = split
        self.sat_size = sat_size
        self.grd_size = tuple(grd_size)
        self.satmap_transform = _build_transform((sat_size, sat_size), use_augmentation)
        self.grdimage_transform = _build_transform(self.grd_size, use_augmentation)

        self.samples = []
        for city in AREA_CITIES[area][split]:
            with open(_label_path(root, city, area, split, corrected_labels), "r", encoding="utf-8") as handle:
                for line in handle:
                    fields = line.split()
                    if not fields:
                        continue
                    self.samples.append((city, fields[0], fields[1], float(fields[2]), float(fields[3])))

    def __len__(self) -> int:
        return len(self.samples)

    def pixel_to_coord(self, row_offset: float, col_offset: float) -> torch.Tensor:
        scale = self.sat_size / SAT_ORI_SIZE
        ground_x = self.sat_size / 2 - 1 - np.round(col_offset * scale)
        ground_y = self.sat_size / 2 - 1 + np.round(row_offset * scale)
        coord = torch.tensor([ground_x, ground_y], dtype=torch.float32)
        return coord / (self.sat_size - 1.0) * 2.0 - 1.0

    def __getitem__(self, idx: int):
        city, grd_name, sat_name, row_offset, col_offset = self.samples[idx]

        grd_img = _load_rgb_image(os.path.join(self.root, city, GRDIMAGE_DIR, grd_name), self.grdimage_transform)
        sat_map = _load_rgb_image(os.path.join(self.root, city, SATMAP_DIR, sat_name), self.satmap_transform)

        meter_per_pixel = (CITY_METER_PER_PIXEL[city] * SAT_ORI_SIZE / self.sat_size) / 2

        return (
            sat_map,
            grd_img,
            self.pixel_to_coord(row_offset, col_offset),
            torch.tensor(meter_per_pixel, dtype=torch.float32),
        )


def load_train_data(batch_size: int, area: str = "same", root: str = ROOT_DIR, shuffle: bool = True, use_augmentation: bool = False, corrected_labels: bool = False, sat_size: int = SAT_SIZE, grd_size: Tuple[int, int] = (GRD_IMG_H, GRD_IMG_W), num_workers: int = NUM_WORKERS):
    if use_augmentation:
        print("Training with augmentation enabled.")
    else:
        print("Training without augmentation.")

    train_set = VIGORDataset(root=root, area=area, split="train", sat_size=sat_size, grd_size=grd_size, use_augmentation=use_augmentation, corrected_labels=corrected_labels)
    return DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=True,
    )


def load_test_data(batch_size: int, area: str = "same", root: str = ROOT_DIR, corrected_labels: bool = False, sat_size: int = SAT_SIZE, grd_size: Tuple[int, int] = (GRD_IMG_H, GRD_IMG_W), num_workers: int = NUM_WORKERS):
    test_set = VIGORDataset(root=root, area=area, split="test", sat_size=sat_size, grd_size=grd_size, use_augmentation=False, corrected_labels=corrected_labels)
    return DataLoader(test_set, batch_size=batch_size, shuffle=False, pin_memory=torch.cuda.is_available(), num_workers=num_workers, drop_last=False)
