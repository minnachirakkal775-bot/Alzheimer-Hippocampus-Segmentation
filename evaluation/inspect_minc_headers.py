
from pathlib import Path

import nibabel as nib
import numpy as np

from nibabel.processing import resample_from_to

subject = "003_S_0907"
label_id = "25737"

minc_root = Path(
    "dataset/harp_labels/Labels_100_MINC_Native_Space"
)

nifti_root = Path(
    "dataset/harp_labels/Labels_100_NIFTI_Native_Space"
)

mri_root = Path(
    f"dataset/adni_downloads/ADNI/{subject}"
)

np.set_printoptions(
    precision=5,
    suppress=True
)

mri_files = (
    list(mri_root.rglob("*.nii"))
    + list(mri_root.rglob("*.nii.gz"))
)

if len(mri_files) != 1:
    raise RuntimeError(
        f"Expected one MRI, found {len(mri_files)}"
    )

mri = nib.load(str(mri_files[0]))

print("=" * 65)
print("REFERENCE MRI")
print("=" * 65)

print("Shape:", mri.shape)
print("Orientation:", nib.aff2axcodes(mri.affine))
print("Affine:")
print(mri.affine)

resampled_masks = []

for side in ["L", "R"]:

    print("\n" + "=" * 65)
    print("HIPPOCAMPUS SIDE:", side)
    print("=" * 65)

    minc_path = minc_root / (
        f"ADNI_{subject}_{label_id}_{side}.mnc"
    )

    nifti_path = nifti_root / (
        f"ADNI_{subject}_{label_id}_{side}.nii"
    )

    print("\nMINC file:", minc_path.name)
    print("NIfTI file:", nifti_path.name)

    try:
        minc = nib.load(str(minc_path))

    except Exception as error:
        print("MINC loading failed:", repr(error))
        continue

    nifti = nib.load(str(nifti_path))

    minc_data = np.asarray(minc.dataobj)
    nifti_data = np.asarray(nifti.dataobj)

    minc_mask = minc_data > 0
    nifti_mask = nifti_data > 0

    print("\nMINC image type:", type(minc).__name__)

    print("\nMINC shape:", minc.shape)
    print("MINC spacing:", minc.header.get_zooms())
    print("MINC orientation:",
          nib.aff2axcodes(minc.affine))

    print("\nMINC affine:")
    print(minc.affine)

    print("\nMINC header:")
    print(minc.header)

    print("\nNIfTI shape:", nifti.shape)
    print("NIfTI orientation:",
          nib.aff2axcodes(nifti.affine))

    print("\nNIfTI affine:")
    print(nifti.affine)

    print("\nMINC unique values:")
    print(np.unique(minc_data))

    print("MINC foreground voxels:",
          int(minc_mask.sum()))

    print("NIfTI foreground voxels:",
          int(nifti_mask.sum()))

    print("Same shape:",
          minc.shape == nifti.shape)

    print("Same affine:",
          np.allclose(minc.affine, nifti.affine))

    if minc.shape == nifti.shape:

        print(
            "Identical raw binary arrays:",
            np.array_equal(minc_mask, nifti_mask)
        )

    for name, image, mask in [
        ("MINC", minc, minc_mask),
        ("NIfTI", nifti, nifti_mask),
    ]:

        coords = np.argwhere(mask)

        if len(coords) > 0:

            centroid = coords.mean(axis=0)

            world_centroid = nib.affines.apply_affine(
                image.affine,
                centroid
            )

            print(f"\n{name} centroid (voxel):")
            print(centroid)

            print(f"{name} centroid (RAS mm):")
            print(world_centroid)

    print("\nTesting MINC-to-MRI resampling")

    minc_binary = nib.Nifti1Image(
        minc_mask.astype(np.uint8),
        minc.affine
    )

    resampled = resample_from_to(
        minc_binary,
        (mri.shape, mri.affine),
        order=0,
        mode="constant",
        cval=0
    )

    resampled_mask = (
        np.asarray(resampled.dataobj) > 0
    )

    resampled_masks.append(resampled_mask)

    print(
        "Resampled foreground voxels:",
        int(resampled_mask.sum())
    )

    if resampled_mask.any():

        coords = np.argwhere(resampled_mask)

        print("Resampled bounding box minimum:")
        print(coords.min(axis=0))

        print("Resampled bounding box maximum:")
        print(coords.max(axis=0))

        print("Resampled centroid:")
        print(coords.mean(axis=0))

    else:

        print("WARNING: Resampled mask is empty")

if len(resampled_masks) == 2:

    combined = np.logical_or(
        resampled_masks[0],
        resampled_masks[1]
    )

    print("\n" + "=" * 65)
    print("COMBINED MINC RESAMPLING")
    print("=" * 65)

    print("Combined foreground voxels:",
          int(combined.sum()))

print("\nMINC diagnostics completed.")
