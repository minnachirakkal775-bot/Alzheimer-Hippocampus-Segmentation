import csv
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

split_file = Path(
    "dataset/final/metadata/train_val_test_split.csv"
)

image_dir = Path("dataset/final/normalized_images")
label_dir = Path("dataset/final/labels")

output_dir = Path(
    "evaluation/anatomical_alignment"
)

output_dir.mkdir(parents=True, exist_ok=True)

# Select training subjects only
with open(split_file, newline="") as f:
    subjects = [
        row["Subject ID"]
        for row in csv.DictReader(f)
        if row["Split"].strip().lower() == "train"
    ]

rng = random.Random(42)

selected_subjects = rng.sample(
    subjects, min(5, len(subjects))
)

print("Selected training subjects:")
print(selected_subjects)

views = [
    ("Sagittal", 0),
    ("Coronal", 1),
    ("Axial", 2),
]

for subject in selected_subjects:

    print("\n" + "=" * 60)
    print("Subject:", subject)

    image_path = image_dir / (
        f"{subject}_MRI_normalized.nii.gz"
    )

    label_path = label_dir / (
        f"{subject}_hippocampus.nii.gz"
    )

    image_nii = nib.load(image_path)
    label_nii = nib.load(label_path)

    if (
        image_nii.shape != label_nii.shape
        or not np.allclose(
            image_nii.affine,
            label_nii.affine,
            atol=1e-4
        )
    ):
        print("WARNING: Image-label grid mismatch")
        continue

    # Reorient to closest canonical RAS orientation
    image_nii = nib.as_closest_canonical(image_nii)
    label_nii = nib.as_closest_canonical(label_nii)

    image = image_nii.get_fdata(dtype=np.float32)
    label = label_nii.get_fdata(dtype=np.float32) > 0

    if not label.any():
        print("WARNING: Empty hippocampus label")
        continue

    spacing = image_nii.header.get_zooms()[:3]

    foreground = int(label.sum())

    voxel_volume = abs(
        np.linalg.det(image_nii.affine[:3, :3])
    )

    volume = foreground * voxel_volume

    print("Image shape:", image.shape)
    print("Orientation:", nib.aff2axcodes(image_nii.affine))
    print("Voxel spacing:", spacing)
    print("Foreground voxels:", foreground)
    print(f"Label volume: {volume:.2f} mm3")

    nonzero = image[image != 0]

    if nonzero.size > 0:
        vmin, vmax = np.percentile(
            nonzero, [1, 99]
        )
    else:
        vmin, vmax = image.min(), image.max()

    fig, axes = plt.subplots(
        3, 3, figsize=(15, 14)
    )

    for row, (view_name, axis) in enumerate(views):

        reduce_axes = tuple(
            i for i in range(3) if i != axis
        )

        slice_index = int(
            np.argmax(label.sum(axis=reduce_axes))
        )

        img_slice = np.take(
            image, slice_index, axis=axis
        )

        mask_slice = np.take(
            label, slice_index, axis=axis
        )

        remaining_axes = [
            i for i in range(3) if i != axis
        ]

        aspect = (
            spacing[remaining_axes[1]]
            / spacing[remaining_axes[0]]
        )

        titles = [
            "Original MRI",
            "Ground Truth Overlay",
            "Zoomed Hippocampus",
        ]

        for col in range(3):

            ax = axes[row, col]

            ax.imshow(
                img_slice.T,
                cmap="gray",
                origin="lower",
                vmin=vmin,
                vmax=vmax,
                aspect=aspect
            )

            if col > 0 and mask_slice.any():

                ax.contour(
                    mask_slice.T,
                    levels=[0.5],
                    colors="lime",
                    linewidths=1.2
                )

            if col == 2 and mask_slice.any():

                x, y = np.where(mask_slice)

                margin = 15

                ax.set_xlim(
                    max(0, x.min() - margin),
                    min(
                        img_slice.shape[0] - 1,
                        x.max() + margin
                    )
                )

                ax.set_ylim(
                    max(0, y.min() - margin),
                    min(
                        img_slice.shape[1] - 1,
                        y.max() + margin
                    )
                )

            ax.set_title(
                f"{view_name} - {titles[col]}\n"
                f"Slice: {slice_index}"
            )

            ax.axis("off")

    fig.suptitle(
        f"Anatomical Alignment - {subject}\n"
        f"Green: Ground Truth Hippocampus\n"
        f"Label volume: {volume:.2f} mm3",
        fontsize=16
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    output_path = output_dir / (
        f"{subject}_alignment.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)

print("\nAnatomical visualization completed.")