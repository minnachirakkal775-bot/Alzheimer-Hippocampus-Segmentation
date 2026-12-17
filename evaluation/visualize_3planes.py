
import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference

# Subject for validation
subject = "002_S_0295"
threshold = 0.3

image_path = f"dataset/final/normalized_images/{subject}_MRI_normalized.nii.gz"
label_path = f"dataset/final/labels/{subject}_hippocampus.nii.gz"

image = nib.load(image_path).get_fdata().astype(np.float32)
label = nib.load(label_path).get_fdata()

truth = label > 0

device = torch.device("cpu")

input_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)

# Load both models and generate predictions
predictions = {}

for name, path in [
    ("U-Net V2", "results/training_v2/best_model.pth"),
    ("U-Net V3", "results/training_v3/best_model.pth"),
]:

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = sliding_window_inference(
            input_tensor,
            roi_size=(96, 96, 96),
            sw_batch_size=1,
            predictor=model,
            overlap=0.25,
        )

        probability = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
        predictions[name] = probability >= threshold

    print(
        name,
        "Predicted voxels:",
        int(predictions[name].sum())
    )

    del model

print("Actual voxels:", int(truth.sum()))

# Three array-axis views
views = [
    ("Axis 0 view", 0),
    ("Axis 1 view", 1),
    ("Axis 2 view", 2),
]

fig, axes = plt.subplots(3, 3, figsize=(16, 15))

for row, (view_name, axis) in enumerate(views):

    # Select slice containing maximum ground-truth voxels
    reduce_axes = tuple(i for i in range(3) if i != axis)
    slice_index = int(np.argmax(truth.sum(axis=reduce_axes)))

    if axis == 0:
        img_slice = image[slice_index, :, :]
        truth_slice = truth[slice_index, :, :]
        v2_slice = predictions["U-Net V2"][slice_index, :, :]
        v3_slice = predictions["U-Net V3"][slice_index, :, :]

    elif axis == 1:
        img_slice = image[:, slice_index, :]
        truth_slice = truth[:, slice_index, :]
        v2_slice = predictions["U-Net V2"][:, slice_index, :]
        v3_slice = predictions["U-Net V3"][:, slice_index, :]

    else:
        img_slice = image[:, :, slice_index]
        truth_slice = truth[:, :, slice_index]
        v2_slice = predictions["U-Net V2"][:, :, slice_index]
        v3_slice = predictions["U-Net V3"][:, :, slice_index]

    panels = [
        ("Ground Truth", truth_slice),
        ("U-Net V2", v2_slice),
        ("U-Net V3", v3_slice),
    ]

    for col, (title, pred_slice) in enumerate(panels):

        ax = axes[row, col]

        ax.imshow(
            img_slice.T,
            cmap="gray",
            origin="lower"
        )

        if truth_slice.any():
            ax.contour(
                truth_slice.T,
                levels=[0.5],
                colors="lime",
                linewidths=1.2
            )

        if col != 0 and pred_slice.any():
            ax.contour(
                pred_slice.T,
                levels=[0.5],
                colors="red",
                linewidths=1.2
            )

        ax.set_title(
            f"{view_name} - {title}\nSlice: {slice_index}"
        )

        ax.axis("off")

plt.suptitle(
    f"Three-Plane Hippocampus Segmentation - {subject}\n"
    "Green: Ground Truth | Red: Model Prediction",
    fontsize=15
)

plt.tight_layout()

os.makedirs("evaluation/visualizations", exist_ok=True)

output_path = "evaluation/visualizations/three_plane_comparison.png"

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nVisualization saved:", output_path)

