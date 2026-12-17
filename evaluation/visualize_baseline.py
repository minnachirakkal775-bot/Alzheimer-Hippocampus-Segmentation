import os
import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

from monai.networks.nets import UNet
from monai.inferers import sliding_window_inference

subject = "002_S_0295"
threshold = 0.3

image_path = f"dataset/final/normalized_images/{subject}_MRI_normalized.nii.gz"
label_path = f"dataset/final/labels/{subject}_hippocampus.nii.gz"

image = nib.load(image_path).get_fdata()
label = nib.load(label_path).get_fdata()

device = torch.device("cpu")

input_tensor = torch.from_numpy(
    image.astype(np.float32)
).unsqueeze(0).unsqueeze(0).to(device)

truth = label > 0

# Select a slice containing the most hippocampus voxels
slice_index = int(np.argmax(truth.sum(axis=(0, 1))))

fig, axes = plt.subplots(1, 4, figsize=(20, 6))

axes[0].imshow(image[:, :, slice_index].T, cmap="gray", origin="lower")
axes[0].set_title("Original MRI")

axes[1].imshow(image[:, :, slice_index].T, cmap="gray", origin="lower")
axes[1].contour(
    truth[:, :, slice_index].T,
    levels=[0.5],
    colors="lime",
    linewidths=1.2,
)
axes[1].set_title("Ground Truth")

for index, (name, path) in enumerate([
    ("U-Net V2", "results/training_v2/best_model.pth"),
    ("U-Net V3", "results/training_v3/best_model.pth"),
], start=2):

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)

    checkpoint = torch.load(
        path, map_location=device, weights_only=True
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
        prediction = probability >= threshold

    pred_slice = prediction[:, :, slice_index]

    axes[index].imshow(
        image[:, :, slice_index].T,
        cmap="gray",
        origin="lower",
    )

    axes[index].contour(
        truth[:, :, slice_index].T,
        levels=[0.5],
        colors="lime",
        linewidths=1.2,
    )

    axes[index].contour(
        pred_slice.T,
        levels=[0.5],
        colors="red",
        linewidths=1.2,
    )

    axes[index].set_title(name + "\nGreen: Ground Truth | Red: Prediction")

    print(
        name,
        "| Predicted voxels:", int(prediction.sum()),
        "| Actual voxels:", int(truth.sum()),
    )

    del model

for ax in axes:
    ax.axis("off")

plt.suptitle(
    f"Hippocampus Segmentation Comparison - {subject}",
    fontsize=15,
)
plt.tight_layout()

os.makedirs("evaluation/visualizations", exist_ok=True)

output_path = "evaluation/visualizations/baseline_comparison.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")

print("\nVisualization saved:", output_path)
