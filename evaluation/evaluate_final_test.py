
import os
import csv
import torch

from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
)
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------
split_file = "dataset/final/metadata/train_val_test_split.csv"
image_dir = "dataset/final/normalized_images"
label_dir = "dataset/final/labels"

output_dir = "evaluation/final_test_results"
os.makedirs(output_dir, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Fixed using validation results. Do not tune on test data.
threshold = 0.3

print("Evaluation device:", device)
print("Test threshold:", threshold)


# --------------------------------------------------
# Load ONLY test subjects
# --------------------------------------------------
test_items = []

with open(split_file, newline="") as f:
    for row in csv.DictReader(f):
        if row["Split"].strip().lower() == "test":
            subject = row["Subject ID"].strip()

            image_path = os.path.join(
                image_dir,
                f"{subject}_MRI_normalized.nii.gz",
            )

            label_path = os.path.join(
                label_dir,
                f"{subject}_hippocampus.nii.gz",
            )

            for path in [image_path, label_path]:
                if not os.path.exists(path):
                    raise FileNotFoundError(path)

            test_items.append({
                "subject": subject,
                "image": image_path,
                "label": label_path,
            })


if len(test_items) != 15:
    raise RuntimeError(
        f"Expected 15 test subjects, found {len(test_items)}"
    )

print("Test subjects:", len(test_items))


# --------------------------------------------------
# Load test dataset
# --------------------------------------------------
transform = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    EnsureTyped(keys=["image", "label"]),
])

dataset = CacheDataset(
    data=test_items,
    transform=transform,
    cache_rate=0.2,
    num_workers=0,
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
)


# --------------------------------------------------
# Same 3D U-Net architecture
# --------------------------------------------------
def create_model():
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)


models = {
    "V2_DiceCE": "results/training_v2/best_model.pth",
    "V3_DiceFocal": "results/training_v3/best_model.pth",
}

all_results = []


# --------------------------------------------------
# Evaluate both models
# --------------------------------------------------
for model_name, checkpoint_path in models.items():

    print("\n====================================")
    print("Evaluating:", model_name)
    print("Checkpoint:", checkpoint_path)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model = create_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Original validation Dice:", checkpoint["val_dice"])

    with torch.no_grad():

        for batch in loader:

            image = batch["image"].to(device)
            label = batch["label"].to(device)

            logits = sliding_window_inference(
                image,
                roi_size=(96, 96, 96),
                sw_batch_size=1,
                predictor=model,
                overlap=0.25,
            )

            probability = torch.softmax(logits, dim=1)[:, 1]

            pred = probability >= threshold
            truth = label[:, 0] > 0

            intersection = (pred & truth).sum().float()
            pred_count = pred.sum().float()
            true_count = truth.sum().float()

            dice = (
                2.0 * intersection /
                (pred_count + true_count).clamp_min(1)
            )

            precision = (
                intersection / pred_count.clamp_min(1)
            )

            recall = (
                intersection / true_count.clamp_min(1)
            )

            union = pred_count + true_count - intersection

            iou = intersection / union.clamp_min(1)

            result = {
                "Model": model_name,
                "Subject": batch["subject"][0],
                "Threshold": threshold,
                "Dice": dice.item(),
                "Precision": precision.item(),
                "Recall": recall.item(),
                "IoU": iou.item(),
            }

            all_results.append(result)

            print(
                f'{result["Subject"]} | '
                f'Dice: {result["Dice"]:.5f} | '
                f'Precision: {result["Precision"]:.5f} | '
                f'Recall: {result["Recall"]:.5f} | '
                f'IoU: {result["IoU"]:.5f}'
            )

    del model
    del checkpoint


# --------------------------------------------------
# Save subject-wise metrics
# --------------------------------------------------
detail_path = os.path.join(
    output_dir,
    "test_subject_metrics.csv",
)

with open(detail_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=all_results[0].keys(),
    )
    writer.writeheader()
    writer.writerows(all_results)


# --------------------------------------------------
# Calculate mean subject-wise metrics
# --------------------------------------------------
summary = []

for model_name in models:

    selected = [
        r for r in all_results
        if r["Model"] == model_name
    ]

    if len(selected) != 15:
        raise RuntimeError(
            f"{model_name}: expected 15 results, "
            f"found {len(selected)}"
        )

    summary.append({
        "Model": model_name,
        "Threshold": threshold,
        "Test_Subjects": len(selected),
        "Mean_Dice": sum(r["Dice"] for r in selected) / len(selected),
        "Mean_Precision": sum(r["Precision"] for r in selected) / len(selected),
        "Mean_Recall": sum(r["Recall"] for r in selected) / len(selected),
        "Mean_IoU": sum(r["IoU"] for r in selected) / len(selected),
    })


# --------------------------------------------------
# Save summary metrics
# --------------------------------------------------
summary_path = os.path.join(
    output_dir,
    "test_summary_metrics.csv",
)

with open(summary_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=summary[0].keys(),
    )
    writer.writeheader()
    writer.writerows(summary)


# --------------------------------------------------
# Display final results
# --------------------------------------------------
print("\n========== FINAL TEST RESULTS ==========")

for result in summary:
    print(
        f'{result["Model"]} | '
        f'Dice: {result["Mean_Dice"]:.5f} | '
        f'Precision: {result["Mean_Precision"]:.5f} | '
        f'Recall: {result["Mean_Recall"]:.5f} | '
        f'IoU: {result["Mean_IoU"]:.5f}'
    )

print("\nTest evaluation completed.")
print("Subject metrics:", detail_path)
print("Summary metrics:", summary_path)
