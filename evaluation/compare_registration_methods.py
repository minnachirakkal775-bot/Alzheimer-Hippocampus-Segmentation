
from pathlib import Path

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt

subject = "003_S_0907"

mri_root = Path(
    f"dataset/adni_downloads/ADNI/{subject}"
)

label_root = Path(
    "dataset/harp_labels/Labels_100_NIFTI_Native_Space"
)

registration_root = Path(
    f"results/registration_test/{subject}"
)

output_dir = Path(
    "evaluation/registration_diagnostics"
)

output_dir.mkdir(parents=True, exist_ok=True)

# Locate original files
mri_candidates = (
    list(mri_root.rglob("*.nii"))
    + list(mri_root.rglob("*.nii.gz"))
)

if len(mri_candidates) != 1:
    raise RuntimeError(
        f"Expected one MRI, found {len(mri_candidates)}"
    )

mri_path = mri_candidates[0]

left_path = label_root / (
    f"ADNI_{subject}_25737_L.nii"
)

right_path = label_root / (
    f"ADNI_{subject}_25737_R.nii"
)

transform_path = registration_root / (
    f"{subject}_rigid_transform.tfm"
)

# Read images
mri = sitk.ReadImage(
    str(mri_path), sitk.sitkFloat32
)

left = sitk.ReadImage(str(left_path))
right = sitk.ReadImage(str(right_path))

left = sitk.Cast(left > 0, sitk.sitkUInt8)
right = sitk.Cast(right > 0, sitk.sitkUInt8)

# Print original geometry
def print_geometry(name, image):

    print("\n" + "=" * 60)
    print(name)
    print("Size:", image.GetSize())
    print("Spacing:", image.GetSpacing())
    print("Origin:", image.GetOrigin())
    print("Direction:", image.GetDirection())

    center_index = [
        (s - 1) / 2 for s in image.GetSize()
    ]

    center = image.TransformContinuousIndexToPhysicalPoint(
        center_index
    )

    print("Physical center:", center)


print_geometry("ORIGINAL MRI", mri)
print_geometry("ORIGINAL LEFT LABEL", left)
print_geometry("ORIGINAL RIGHT LABEL", right)

# Method 1: Identity
identity = sitk.Transform(
    3, sitk.sitkIdentity
)

# Method 2: Geometry initialization
geometry = sitk.CenteredTransformInitializer(
    mri,
    sitk.Cast(left, sitk.sitkFloat32),
    sitk.Euler3DTransform(),
    sitk.CenteredTransformInitializerFilter.GEOMETRY
)

# Method 3: Existing registration
existing = sitk.ReadTransform(
    str(transform_path)
)

print("\nGeometry initialization:")
print(geometry.GetParameters())

print("\nExisting transformation:")
print(existing.GetParameters())

methods = {
    "Identity": identity,
    "Geometry": geometry,
    "Existing rigid": existing,
}

masks = {}

for name, transform in methods.items():

    left_resampled = sitk.Resample(
        left,
        mri,
        transform,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8
    )

    right_resampled = sitk.Resample(
        right,
        mri,
        transform,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8
    )

    combined = sitk.Maximum(
        left_resampled,
        right_resampled
    )

    # Convert to canonical LPS orientation for display
    combined = sitk.DICOMOrient(combined, "LPS")

    mask = sitk.GetArrayFromImage(combined) > 0

    masks[name] = mask

    print("\n" + "-" * 60)
    print("Method:", name)
    print("Left voxels:",
          int(sitk.GetArrayFromImage(left_resampled).sum()))
    print("Right voxels:",
          int(sitk.GetArrayFromImage(right_resampled).sum()))
    print("Combined voxels:", int(mask.sum()))

    if mask.any():
        coords = np.argwhere(mask)
        print("Centroid (z,y,x):",
              coords.mean(axis=0))
        print("Bounding box minimum:",
              coords.min(axis=0))
        print("Bounding box maximum:",
              coords.max(axis=0))
    else:
        print("WARNING: Empty resampled mask")

# Compare all masks on the same MRI slices
mri_display = sitk.DICOMOrient(mri, "LPS")
image = sitk.GetArrayFromImage(mri_display)

nonzero = image[
    np.isfinite(image) & (image != 0)
]

vmin, vmax = np.percentile(nonzero, [1, 99])

union = np.logical_or.reduce(
    list(masks.values())
)

if not union.any():
    raise RuntimeError("All resampled masks are empty")

views = [
    ("Sagittal", 2),
    ("Coronal", 1),
    ("Axial", 0),
]

fig, axes = plt.subplots(
    3, 4, figsize=(20, 15)
)

for row, (view_name, axis) in enumerate(views):

    reduce_axes = tuple(
        i for i in range(3) if i != axis
    )

    index = int(
        np.argmax(union.sum(axis=reduce_axes))
    )

    img_slice = np.take(
        image, index, axis=axis
    )

    titles = ["Original MRI"] + list(masks.keys())

    for col, title in enumerate(titles):

        ax = axes[row, col]

        ax.imshow(
            img_slice,
            cmap="gray",
            origin="lower",
            vmin=vmin,
            vmax=vmax
        )

        if col > 0:

            mask_slice = np.take(
                masks[title],
                index,
                axis=axis
            )

            if mask_slice.any():
                ax.contour(
                    mask_slice,
                    levels=[0.5],
                    colors="lime",
                    linewidths=1.2
                )

        ax.set_title(
            f"{view_name} - {title}\n"
            f"Slice: {index}"
        )

        ax.axis("off")

fig.suptitle(
    f"Registration Method Comparison - {subject}\n"
    "Green: Hippocampus Label",
    fontsize=17
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

output_path = output_dir / (
    f"{subject}_registration_comparison.png"
)

plt.savefig(
    output_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

print("\nComparison saved:", output_path)
print("Registration diagnostics completed.")
