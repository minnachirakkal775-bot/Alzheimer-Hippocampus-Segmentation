import os
import csv
import nibabel as nib
import numpy as np

split_file = "dataset/final/metadata/train_val_test_split.csv"
image_dir = "dataset/final/normalized_images"
label_dir = "dataset/final/labels"

with open(split_file, newline="") as f:
    rows = list(csv.DictReader(f))

print("Total subjects:", len(rows))
print("CSV columns:", rows[0].keys() if rows else "No rows found")

for split in ["train", "validation", "test"]:
    subjects = [r for r in rows if r["Split"].strip().lower() == split]
    print(f"\n{split.upper()} subjects:", len(subjects))

    if not subjects:
        continue

    row = subjects[0]
    subject = row["Subject ID"]

    image_path = os.path.join(
        image_dir, f"{subject}_MRI_normalized.nii.gz"
    )
    label_path = os.path.join(
        label_dir, f"{subject}_hippocampus.nii.gz"
    )

    print("Subject:", subject)

    if not os.path.exists(image_path):
        print("IMAGE NOT FOUND:", image_path)
        continue

    if not os.path.exists(label_path):
        print("LABEL NOT FOUND:", label_path)
        continue

    image = nib.load(image_path)
    label = nib.load(label_path)

    image_data = image.get_fdata()
    label_data = label.get_fdata()

    print("Image shape:", image_data.shape)
    print("Label shape:", label_data.shape)
    print("Image range:", image_data.min(), image_data.max())
    print("Label unique values:", np.unique(label_data))
    print("Foreground voxels:", np.count_nonzero(label_data))
    print("Image affine:\n", image.affine)
    print("Label affine:\n", label.affine)
