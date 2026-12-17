
import os
import csv
import numpy as np
import torch

from monai.data import Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    RandCropByPosNegLabeld,
)

csv_path = "dataset/final/metadata/train_val_test_split.csv"
image_dir = "dataset/final/normalized_images"
label_dir = "dataset/final/labels"

items = []

with open(csv_path, newline="") as f:
    for row in csv.DictReader(f):
        if row["Split"].strip().lower() == "train":
            subject = row["Subject ID"]
            items.append({
                "image": os.path.join(
                    image_dir, f"{subject}_MRI_normalized.nii.gz"
                ),
                "label": os.path.join(
                    label_dir, f"{subject}_hippocampus.nii.gz"
                ),
            })

transform = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    EnsureTyped(keys=["image", "label"]),
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=(96, 96, 96),
        pos=4,
        neg=1,
        num_samples=2,
        image_key="image",
        image_threshold=0,
    ),
])

dataset = Dataset(data=items, transform=None)

positive_crops = 0
negative_crops = 0
empty_crops = 0

print("Testing crop sampling on 5 training subjects...\n")

for index in range(5):

    sample = transform(dataset[index])

    for crop in sample:

        label = crop["label"]
        image = crop["image"]

        foreground = int((label > 0).sum())
        total = label.numel()

        if foreground > 0:
            positive_crops += 1
            crop_type = "Contains hippocampus"
        else:
            negative_crops += 1
            crop_type = "No hippocampus"

        if foreground == 0:
            empty_crops += 1

        print(
            f"Subject {index + 1} | "
            f"{crop_type} | "
            f"Foreground voxels: {foreground} | "
            f"Foreground percentage: {100 * foreground / total:.4f}%"
        )

print("\n========== SUMMARY ==========")
print("Total crops:", positive_crops + negative_crops)
print("Crops containing hippocampus:", positive_crops)
print("Crops without hippocampus:", negative_crops)
print("Empty crops:", empty_crops)
