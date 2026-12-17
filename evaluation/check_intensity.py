import os
import csv
import nibabel as nib
import numpy as np

csv_path = "dataset/final/metadata/train_val_test_split.csv"
image_dir = "dataset/final/normalized_images"
label_dir = "dataset/final/labels"

results = []

with open(csv_path, "r", newline="") as f:
    subjects = [
        row["Subject ID"]
        for row in csv.DictReader(f)
        if row["Split"].strip().lower() == "train"
    ]

print("Training subjects:", len(subjects))

for subject in subjects:

    image_path = os.path.join(
        image_dir, f"{subject}_MRI_normalized.nii.gz"
    )
    label_path = os.path.join(
        label_dir, f"{subject}_hippocampus.nii.gz"
    )

    if not os.path.exists(image_path) or not os.path.exists(label_path):
        print("Missing file:", subject)
        continue

    image = nib.load(image_path).get_fdata(dtype=np.float32)
    label = nib.load(label_path).get_fdata()

    mask = label > 0

    if image.shape != label.shape or not mask.any():
        print("Invalid image or label:", subject)
        continue

    inside = image[mask]
    outside = image[~mask]

    results.append({
        "Subject": subject,
        "MRI_Min": float(np.min(image)),
        "MRI_Max": float(np.max(image)),
        "MRI_Mean": float(np.mean(image)),
        "Hippocampus_Mean": float(np.mean(inside)),
        "Background_Mean": float(np.mean(outside)),
        "Hippocampus_Positive_Percent": float(
            np.mean(inside > 0) * 100
        ),
        "Hippocampus_Negative_Percent": float(
            np.mean(inside <= 0) * 100
        ),
        "Hippocampus_Voxels": int(mask.sum())
    })

output_dir = "evaluation/intensity_diagnostics"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "training_intensity_report.csv")

if results:
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\nSuccessfully analyzed:", len(results), "subjects")
    print("\nAverage training statistics:")

    for key in [
        "MRI_Min",
        "MRI_Max",
        "MRI_Mean",
        "Hippocampus_Mean",
        "Background_Mean",
        "Hippocampus_Positive_Percent",
        "Hippocampus_Negative_Percent",
    ]:
        values = [r[key] for r in results]
        print(f"{key}: {np.mean(values):.4f}")

    print("\nReport saved:", output_path)
else:
    print("No valid subjects were analyzed.")
