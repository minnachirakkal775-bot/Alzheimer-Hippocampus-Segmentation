import os
import csv
import torch
from monai.data import CacheDataset, DataLoader
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped
from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference

# Paths
split_file = "dataset/final/metadata/train_val_test_split.csv"
image_dir = "dataset/final/normalized_images"
label_dir = "dataset/final/labels"

output_dir = "evaluation/baseline_comparison"
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Evaluation device:", device)

# Load validation subjects
val_items = []

with open(split_file, newline="") as f:
    for row in csv.DictReader(f):
        if row["Split"].strip().lower() == "validation":
            subject = row["Subject ID"]

            val_items.append({
                "subject": subject,
                "image": os.path.join(
                    image_dir, f"{subject}_MRI_normalized.nii.gz"
                ),
                "label": os.path.join(
                    label_dir, f"{subject}_hippocampus.nii.gz"
                ),
            })

if not val_items:
    raise RuntimeError("No validation subjects found.")

transform = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    EnsureTyped(keys=["image", "label"]),
])

dataset = CacheDataset(
    data=val_items,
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

# Same architecture used by both checkpoints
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

thresholds = [0.3, 0.5]
all_results = []

for model_name, checkpoint_path in models.items():

    print("\n====================================")
    print("Evaluating:", model_name)
    print("Checkpoint:", checkpoint_path)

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
            truth = label[:, 0] > 0

            for threshold in thresholds:

                pred = probability >= threshold

                intersection = (pred & truth).sum().float()
                pred_count = pred.sum().float()
                true_count = truth.sum().float()

                dice = (
                    2 * intersection /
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
                    f'Threshold: {threshold} | '
                    f'Dice: {result["Dice"]:.4f}'
                )

    del model
    del checkpoint

# Save individual subject results
detail_path = os.path.join(output_dir, "subject_metrics.csv")

with open(detail_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
    writer.writeheader()
    writer.writerows(all_results)

# Calculate mean metrics
summary = []

for model_name in models:
    for threshold in thresholds:

        selected = [
            r for r in all_results
            if r["Model"] == model_name
            and r["Threshold"] == threshold
        ]

        summary.append({
            "Model": model_name,
            "Threshold": threshold,
            "Mean_Dice": sum(r["Dice"] for r in selected) / len(selected),
            "Mean_Precision": sum(r["Precision"] for r in selected) / len(selected),
            "Mean_Recall": sum(r["Recall"] for r in selected) / len(selected),
            "Mean_IoU": sum(r["IoU"] for r in selected) / len(selected),
        })

summary_path = os.path.join(output_dir, "summary_metrics.csv")

with open(summary_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\n========== FINAL BASELINE RESULTS ==========")

for result in summary:
    print(
        f'{result["Model"]} | '
        f'Threshold {result["Threshold"]} | '
        f'Dice: {result["Mean_Dice"]:.5f} | '
        f'Precision: {result["Mean_Precision"]:.5f} | '
        f'Recall: {result["Mean_Recall"]:.5f} | '
        f'IoU: {result["Mean_IoU"]:.5f}'
    )

print("\nEvaluation completed.")
print("Subject metrics:", detail_path)
print("Summary metrics:", summary_path)
