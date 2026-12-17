
import os
import torch
import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CSV_PATH = "dataset/final/metadata/train_val_test_split.csv"

IMAGE_DIR = "dataset/final/normalized_images"
LABEL_DIR = "dataset/final/labels"

V2_CHECKPOINT = "results/training_v2/best_model.pth"
V3_CHECKPOINT = "results/training_v3/best_model.pth"

OUTPUT_DIR = "evaluation/final_test_results/visualizations"

THRESHOLD = 0.3
DEVICE = torch.device("cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD TEST SUBJECTS
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

test_df = df[df["Split"].str.lower() == "test"]

print("Test subjects:", len(test_df))

if len(test_df) != 15:
    raise ValueError("Expected exactly 15 test subjects.")

# --------------------------------------------------
# MODEL CREATION
# --------------------------------------------------

def load_model(checkpoint_path):

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


print("\nLoading V2 model...")
model_v2 = load_model(V2_CHECKPOINT)

print("Loading V3 model...")
model_v3 = load_model(V3_CHECKPOINT)

models = [
    ("V2 DiceCE", model_v2),
    ("V3 DiceFocal", model_v3),
]

# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict(model, image):

    input_tensor = (
        torch.from_numpy(image)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        logits = sliding_window_inference(
            input_tensor,
            roi_size=(96, 96, 96),
            sw_batch_size=1,
            predictor=model,
            overlap=0.25,
        )

        probability = torch.softmax(logits, dim=1)[0, 1]

        prediction = (
            probability.cpu().numpy() >= THRESHOLD
        )

    return prediction


# --------------------------------------------------
# VISUALIZATION FUNCTION
# --------------------------------------------------

def get_slice(array, axis, index):

    if axis == 0:
        return array[index, :, :]

    elif axis == 1:
        return array[:, index, :]

    return array[:, :, index]


def create_visualization(subject, image, truth, predictions):

    axes_info = [
        ("Axis 0", 0),
        ("Axis 1", 1),
        ("Axis 2", 2),
    ]

    fig, axes = plt.subplots(
        3, 4,
        figsize=(17, 12)
    )

    for row, (axis_name, axis) in enumerate(axes_info):

        reduce_axes = tuple(
            i for i in range(3) if i != axis
        )

        slice_index = int(
            np.argmax(truth.sum(axis=reduce_axes))
        )

        img_slice = get_slice(image, axis, slice_index)
        truth_slice = get_slice(truth, axis, slice_index)

        v2_slice = get_slice(
            predictions["V2 DiceCE"], axis, slice_index
        )

        v3_slice = get_slice(
            predictions["V3 DiceFocal"], axis, slice_index
        )

        panels = [
            ("Original MRI", None),
            ("Ground Truth", truth_slice),
            ("V2 DiceCE", v2_slice),
            ("V3 DiceFocal", v3_slice),
        ]

        for col, (title, mask) in enumerate(panels):

            ax = axes[row, col]

            ax.imshow(
                img_slice.T,
                cmap="gray",
                origin="lower"
            )

            if col == 1 and mask.any():

                ax.contour(
                    mask.T,
                    levels=[0.5],
                    colors="lime",
                    linewidths=1.3
                )

            elif col >= 2:

                if truth_slice.any():
                    ax.contour(
                        truth_slice.T,
                        levels=[0.5],
                        colors="lime",
                        linewidths=1.0
                    )

                if mask.any():
                    ax.contour(
                        mask.T,
                        levels=[0.5],
                        colors="red",
                        linewidths=1.3
                    )

            ax.set_title(
                f"{axis_name} - {title}\nSlice: {slice_index}"
            )

            ax.axis("off")

    fig.suptitle(
        f"Final Test Segmentation Comparison - {subject}\n"
        "Green: Ground Truth | Red: Model Prediction",
        fontsize=15
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{subject}_final_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


# --------------------------------------------------
# PROCESS ALL TEST SUBJECTS
# --------------------------------------------------

for _, row in test_df.iterrows():

    subject = str(row["Subject ID"])

    print("\nProcessing:", subject)

    image_path = os.path.join(
        IMAGE_DIR,
        f"{subject}_MRI_normalized.nii.gz"
    )

    label_path = os.path.join(
        LABEL_DIR,
        f"{subject}_hippocampus.nii.gz"
    )

    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)

    if not os.path.exists(label_path):
        raise FileNotFoundError(label_path)

    image = nib.load(image_path).get_fdata().astype(np.float32)
    label = nib.load(label_path).get_fdata()

    truth = label > 0

    predictions = {}

    for name, model in models:

        predictions[name] = predict(model, image)

        print(
            name,
            "Predicted voxels:",
            int(predictions[name].sum())
        )

    print("Actual voxels:", int(truth.sum()))

    create_visualization(
        subject,
        image,
        truth,
        predictions
    )

print("\nAll 15 test visualizations completed!")

del model_v2, model_v3
