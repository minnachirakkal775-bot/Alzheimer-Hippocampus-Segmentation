
import os
import csv
import nibabel as nib
import numpy as np

split_file = "dataset/final/metadata/train_val_test_split.csv"
image_dir = "dataset/final/normalized_images"
label_dir = "dataset/final/labels"

output_file = "evaluation/all_subjects_audit.csv"

with open(split_file, newline="") as f:
    subjects = list(csv.DictReader(f))

results = []

print("Starting complete dataset audit...")
print("Total subjects:", len(subjects))

for row in subjects:
    subject = row["Subject ID"].strip()
    split = row["Split"].strip()

    image_path = os.path.join(
        image_dir, f"{subject}_MRI_normalized.nii.gz"
    )
    label_path = os.path.join(
        label_dir, f"{subject}_hippocampus.nii.gz"
    )

    result = {
        "Subject": subject,
        "Split": split,
        "Image_Shape": "",
        "Label_Shape": "",
        "Shape_Match": False,
        "Affine_Match": False,
        "Image_Finite": False,
        "Label_Values": "",
        "Foreground_Voxels": 0,
        "Image_Min": "",
        "Image_Max": "",
        "Image_Mean": "",
        "Status": "OK",
    }

    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError("MRI missing")

        if not os.path.exists(label_path):
            raise FileNotFoundError("Label missing")

        image = nib.load(image_path)
        label = nib.load(label_path)

        img = image.get_fdata(dtype=np.float32)
        lbl = label.get_fdata(dtype=np.float32)

        shape_match = img.shape == lbl.shape
        affine_match = np.allclose(
            image.affine, label.affine, atol=1e-4
        )

        finite = (
            np.isfinite(img).all()
            and np.isfinite(lbl).all()
        )

        unique_values = np.unique(lbl)
        foreground = int(np.count_nonzero(lbl > 0))

        result.update({
            "Image_Shape": str(img.shape),
            "Label_Shape": str(lbl.shape),
            "Shape_Match": shape_match,
            "Affine_Match": affine_match,
            "Image_Finite": finite,
            "Label_Values": str(unique_values.tolist()),
            "Foreground_Voxels": foreground,
            "Image_Min": float(np.min(img)),
            "Image_Max": float(np.max(img)),
            "Image_Mean": float(np.mean(img)),
        })

        if not shape_match:
            result["Status"] = "SHAPE_MISMATCH"
        elif not affine_match:
            result["Status"] = "AFFINE_MISMATCH"
        elif not finite:
            result["Status"] = "NON_FINITE_VALUES"
        elif foreground == 0:
            result["Status"] = "EMPTY_LABEL"
        elif not np.all(np.isin(unique_values, [0, 1])):
            result["Status"] = "NON_BINARY_LABEL"

    except Exception as e:
        result["Status"] = str(e)

    results.append(result)

    print(
        f'{subject} | {split} | '
        f'{result["Status"]}'
    )

os.makedirs("evaluation", exist_ok=True)

with open(output_file, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\n========== AUDIT SUMMARY ==========")
print("Total:", len(results))
print(
    "Passed:",
    sum(r["Status"] == "OK" for r in results)
)
print(
    "Issues:",
    sum(r["Status"] != "OK" for r in results)
)
print("Report saved:", output_file)
