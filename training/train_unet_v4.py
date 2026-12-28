
import os
import csv
import torch

from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    SpatialPadd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
)
from monai.networks.nets import UNet
from monai.losses import DiceFocalLoss
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism


# ==================================================
# 1. CONFIGURATION
# ==================================================

set_determinism(seed=42)

split_file = "dataset/final/metadata/train_val_test_split.csv"
image_dir = "dataset/final/normalized_images"
label_dir = "dataset/final/labels"

checkpoint_dir = "results/training_v4"

os.makedirs(checkpoint_dir, exist_ok=True)

latest_checkpoint = os.path.join(
    checkpoint_dir, "latest.pth"
)

best_checkpoint = os.path.join(
    checkpoint_dir, "best_model.pth"
)

history_file = os.path.join(
    checkpoint_dir, "training_history.csv"
)

# Protect previous V4 experiments
if any(os.path.exists(p) for p in [
    latest_checkpoint, best_checkpoint, history_file
]):
    raise RuntimeError(
        "V4 results already exist. "
        "Use a new checkpoint directory."
    )

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

patch_size = (64, 64, 64)
num_samples = 4
epochs = 50
learning_rate = 1e-4

validation_threshold = 0.3

print("Device:", device)
print("Patch size:", patch_size)
print("Maximum epochs:", epochs)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# 2. LOAD TRAINING AND VALIDATION SUBJECTS
# ==================================================

train_items = []
val_items = []

seen_subjects = set()

with open(split_file, newline="") as f:

    for row in csv.DictReader(f):

        subject = row["Subject ID"].strip()
        split = row["Split"].strip().lower()

        if subject in seen_subjects:
            raise RuntimeError(
                f"Duplicate subject: {subject}"
            )

        seen_subjects.add(subject)

        # Do not load test subjects during training
        if split not in ["train", "validation"]:
            continue

        item = {
            "image": os.path.join(
                image_dir,
                f"{subject}_MRI_normalized.nii.gz"
            ),
            "label": os.path.join(
                label_dir,
                f"{subject}_hippocampus.nii.gz"
            ),
        }

        for path in item.values():

            if not os.path.exists(path):
                raise FileNotFoundError(path)

        if split == "train":
            train_items.append(item)

        elif split == "validation":
            val_items.append(item)

if not train_items or not val_items:
    raise RuntimeError(
        "Training or validation dataset is empty."
    )

print("Training subjects:", len(train_items))
print("Validation subjects:", len(val_items))


# ==================================================
# 3. IMPROVED TRAINING TRANSFORMS
# ==================================================

train_transform = Compose([

    LoadImaged(
        keys=["image", "label"]
    ),

    EnsureChannelFirstd(
        keys=["image", "label"]
    ),

    EnsureTyped(
        keys=["image", "label"]
    ),

    SpatialPadd(
        keys=["image", "label"],
        spatial_size=patch_size,
        mode="constant",
    ),

    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=patch_size,
        pos=4,
        neg=1,
        num_samples=num_samples,
        image_key="image",
        image_threshold=0,
    ),

    RandFlipd(
        keys=["image", "label"],
        prob=0.5,
        spatial_axis=0,
    ),

    RandScaleIntensityd(
        keys=["image"],
        factors=0.1,
        prob=0.5,
    ),

    RandShiftIntensityd(
        keys=["image"],
        offsets=0.1,
        prob=0.5,
    ),

])


# ==================================================
# 4. VALIDATION TRANSFORMS
# ==================================================

val_transform = Compose([

    LoadImaged(
        keys=["image", "label"]
    ),

    EnsureChannelFirstd(
        keys=["image", "label"]
    ),

    EnsureTyped(
        keys=["image", "label"]
    ),

])


# ==================================================
# 5. DATASETS AND DATALOADERS
# ==================================================

train_ds = CacheDataset(
    data=train_items,
    transform=train_transform,
    cache_rate=0.2,
    num_workers=0,
)

val_ds = CacheDataset(
    data=val_items,
    transform=val_transform,
    cache_rate=0.2,
    num_workers=0,
)

train_loader = DataLoader(
    train_ds,
    batch_size=1,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    val_ds,
    batch_size=1,
    shuffle=False,
    num_workers=0,
)


# ==================================================
# 6. 3D U-NET MODEL
# ==================================================

model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    channels=(16, 32, 64, 128),
    strides=(2, 2, 2),
    num_res_units=2,
).to(device)


# ==================================================
# 7. IMPROVED LOSS FUNCTION
# ==================================================

loss_function = DiceFocalLoss(
    include_background=False,
    to_onehot_y=True,
    softmax=True,
    gamma=2.0,
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5,
)


# ==================================================
# 8. VALIDATION FUNCTION
# ==================================================

def validate():

    model.eval()

    dice_scores = []
    precision_scores = []
    recall_scores = []
    iou_scores = []

    with torch.no_grad():

        for batch in val_loader:

            image = batch["image"].to(device)
            label = batch["label"].to(device)

            logits = sliding_window_inference(
                image,
                roi_size=patch_size,
                sw_batch_size=1,
                predictor=model,
                overlap=0.5,
                mode="gaussian",
            )

            probability = torch.softmax(
                logits, dim=1
            )[:, 1]

            pred = probability >= validation_threshold
            truth = label[:, 0] > 0

            intersection = (
                pred & truth
            ).sum().float()

            pred_count = pred.sum().float()
            true_count = truth.sum().float()

            dice = (
                2.0 * intersection /
                (pred_count + true_count).clamp_min(1)
            )

            precision = (
                intersection /
                pred_count.clamp_min(1)
            )

            recall = (
                intersection /
                true_count.clamp_min(1)
            )

            union = (
                pred_count + true_count - intersection
            )

            iou = (
                intersection /
                union.clamp_min(1)
            )

            dice_scores.append(dice.item())
            precision_scores.append(precision.item())
            recall_scores.append(recall.item())
            iou_scores.append(iou.item())

    return {
        "Dice": sum(dice_scores) / len(dice_scores),
        "Precision": (
            sum(precision_scores) / len(precision_scores)
        ),
        "Recall": sum(recall_scores) / len(recall_scores),
        "IoU": sum(iou_scores) / len(iou_scores),
    }


# ==================================================
# 9. INITIALIZE TRAINING HISTORY
# ==================================================

with open(history_file, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Epoch",
        "Train_Loss",
        "Validation_Dice",
        "Validation_Precision",
        "Validation_Recall",
        "Validation_IoU",
        "Learning_Rate",
    ])


# ==================================================
# 10. TRAIN V4 MODEL FROM SCRATCH
# ==================================================

best_dice = -1.0
best_epoch = 0

print("\n========== STARTING V4 TRAINING ==========")

for epoch in range(1, epochs + 1):

    model.train()

    running_loss = 0.0
    steps = 0

    for batch in train_loader:

        # Process one crop at a time to reduce GPU memory
        for index in range(batch["image"].shape[0]):

            images = batch["image"][
                index:index + 1
            ].to(device)

            labels = batch["label"][
                index:index + 1
            ].to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)

            loss = loss_function(
                outputs, labels
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            running_loss += loss.item()
            steps += 1

    average_loss = running_loss / max(steps, 1)

    metrics = validate()

    val_dice = metrics["Dice"]

    scheduler.step(val_dice)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch:02d}/{epochs} | "
        f"Loss: {average_loss:.5f} | "
        f"Dice: {val_dice:.5f} | "
        f"Precision: {metrics['Precision']:.5f} | "
        f"Recall: {metrics['Recall']:.5f} | "
        f"IoU: {metrics['IoU']:.5f} | "
        f"LR: {current_lr:.8f}"
    )


    # ----------------------------------------------
    # Save training history
    # ----------------------------------------------

    with open(history_file, "a", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            epoch,
            average_loss,
            val_dice,
            metrics["Precision"],
            metrics["Recall"],
            metrics["IoU"],
            current_lr,
        ])


    # ----------------------------------------------
    # Save model checkpoint
    # ----------------------------------------------

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss": average_loss,
        "val_dice": val_dice,
        "val_precision": metrics["Precision"],
        "val_recall": metrics["Recall"],
        "val_iou": metrics["IoU"],
        "validation_threshold": validation_threshold,
        "loss_name": "DiceFocalLoss",
        "include_background": False,
        "patch_size": patch_size,
        "inference_overlap": 0.5,
        "inference_mode": "gaussian",
        "model_version": "V4",
    }

    torch.save(
        checkpoint,
        latest_checkpoint
    )


    # ----------------------------------------------
    # Save best-performing model
    # ----------------------------------------------

    if val_dice > best_dice:

        best_dice = val_dice
        best_epoch = epoch

        torch.save(
            checkpoint,
            best_checkpoint
        )

        print("New best V4 model saved.")


# ==================================================
# 11. FINAL TRAINING SUMMARY
# ==================================================

print("\n========== V4 TRAINING COMPLETED ==========")

print("Best epoch:", best_epoch)
print("Best validation Dice:", best_dice)
print("Best Dice percentage:", best_dice * 100)

print("Best model:", best_checkpoint)
print("Latest model:", latest_checkpoint)
print("Training history:", history_file)
