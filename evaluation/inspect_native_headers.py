
from pathlib import Path

import nibabel as nib
import numpy as np

subject = "003_S_0907"

mri_root = Path(
    f"dataset/adni_downloads/ADNI/{subject}"
)

label_root = Path(
    "dataset/harp_labels/Labels_100_NIFTI_Native_Space"
)

mri_files = (
    list(mri_root.rglob("*.nii"))
    + list(mri_root.rglob("*.nii.gz"))
)

if len(mri_files) != 1:
    raise RuntimeError(
        f"Expected one MRI, found {len(mri_files)}"
    )

files = {
    "Original MRI": mri_files[0],

    "Original left label": label_root / (
        f"ADNI_{subject}_25737_L.nii"
    ),

    "Original right label": label_root / (
        f"ADNI_{subject}_25737_R.nii"
    ),
}

np.set_printoptions(
    precision=5,
    suppress=True
)

for name, path in files.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    image = nib.load(str(path))
    header = image.header

    print("Filename:", path.name)
    print("Shape:", image.shape)
    print("Voxel spacing:", header.get_zooms())
    print("Data type:", header.get_data_dtype())

    print("\nOrientation:")
    print(nib.aff2axcodes(image.affine))

    print("\nSelected affine:")
    print(image.affine)

    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)

    print("\nQform code:", qcode)
    print("Qform matrix:")
    print(qform)

    print("\nSform code:", scode)
    print("Sform matrix:")
    print(sform)

    print("\nFallback affine:")
    print(header.get_base_affine())

    print("\nHeader fields:")

    fields = [
        "pixdim",
        "qoffset_x",
        "qoffset_y",
        "qoffset_z",
        "quatern_b",
        "quatern_c",
        "quatern_d",
        "srow_x",
        "srow_y",
        "srow_z",
        "xyzt_units",
        "descrip",
    ]

    for field in fields:
        print(f"{field}: {header[field]}")

    center_voxel = (
        np.array(image.shape[:3]) - 1
    ) / 2

    center_world = nib.affines.apply_affine(
        image.affine,
        center_voxel
    )

    print("\nImage center voxel:")
    print(center_voxel)

    print("Image center world (RAS mm):")
    print(center_world)

    if "label" in name.lower():

        data = np.asarray(image.dataobj)

        print("\nUnique label values:")
        print(np.unique(data))

        coords = np.argwhere(data > 0)

        print("Foreground voxels:", len(coords))

        if len(coords) > 0:

            centroid = coords.mean(axis=0)

            world_centroid = nib.affines.apply_affine(
                image.affine,
                centroid
            )

            print("Foreground bounding box minimum:")
            print(coords.min(axis=0))

            print("Foreground bounding box maximum:")
            print(coords.max(axis=0))

            print("Foreground centroid (voxel):")
            print(centroid)

            print("Foreground centroid (RAS mm):")
            print(world_centroid)

print("\nNative header inspection completed.")
