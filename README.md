# Alzheimer's Disease – Hippocampus Segmentation Using Deep Learning

![Python](https://img.shields.io/badge/Python-3.11.0-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)
![MONAI](https://img.shields.io/badge/MONAI-1.6.1-4B8BBE)
![Dataset](https://img.shields.io/badge/Data-ADNI%20%2F%20EADC--ADNI%20HarP-0A66C2)
![Status](https://img.shields.io/badge/Status-Baseline%20Evaluated%20%7C%20Iteration%20Ongoing-orange)

An academic deep learning project for automated 3D hippocampus segmentation from T1-weighted structural brain MRI scans using a PyTorch and MONAI 3D U-Net pipeline. The repository covers MRI inspection, DICOM-to-NIfTI conversion, EADC-ADNI Harmonized Protocol (HarP) label registration and quality control, z-score intensity normalization, leak-free subject-level splitting, patch-based 3D U-Net training, validation threshold analysis, and held-out test evaluation.

> **Research notice:** Current baseline models (`V2_DiceCE` and `V3_DiceFocal`) are evaluated end-to-end on 15 held-out test subjects, achieving mean Dice scores of **0.1430** and **0.1415**, respectively. These results establish reproducible baselines and highlight label-alignment, class-imbalance, and data-augmentation bottlenecks rather than production-ready accuracy. This repository is strictly for academic research and is **not** a clinically validated diagnostic tool.

---

## Table of Contents

1. [Project Title](#alzheimers-disease--hippocampus-segmentation-using-deep-learning)
2. [Project Overview](#project-overview)
3. [Project Status](#project-status)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [System Architecture](#system-architecture)
7. [Technology Stack](#technology-stack)
8. [Repository Structure](#repository-structure)
9. [Installation and Setup](#installation-and-setup)
10. [How to Run the Project](#how-to-run-the-project)
11. [Model Training Configuration](#model-training-configuration)
12. [Results and Evaluation](#results-and-evaluation)
13. [Challenges and Limitations](#challenges-and-limitations)
14. [Future Improvements](#future-improvements)
15. [References and Acknowledgements](#references-and-acknowledgements)
16. [Disclaimer](#disclaimer)

---

## Project Overview

The hippocampus plays a central role in memory formation and is one of the earliest brain structures affected by atrophy in Alzheimer's disease (AD). Reliable volumetric segmentation of the hippocampus from T1-weighted MRI supports quantitative neuroimaging research, longitudinal atrophy tracking, and downstream biomarker studies. Manual tracing is accurate but labor-intensive and subject to inter-rater variability, motivating automated 3D deep learning approaches.

Hippocampus segmentation alone **does not** diagnose Alzheimer's disease or determine clinical disease stage. Instead, it serves as a foundational anatomical localization and measurement step that could feed into broader, independently validated research workflows.

### Objectives

- Organize and validate authorized ADNI T1-weighted brain MRI scans and EADC-ADNI HarP reference labels.
- Implement reproducible DICOM-to-NIfTI conversion, geometry checks, quality control, and intensity normalization.
- Construct a zero-overlap, subject-level train/validation/test split.
- Train and compare patch-based 3D U-Net baselines using PyTorch and MONAI under laptop GPU memory constraints (4 GB VRAM).
- Evaluate models quantitatively (Dice, IoU, Precision, Recall) and qualitatively on validation and held-out test cohorts.
- Document failure modes transparently to guide label-alignment and model-improvement iterations.
- *(Long-term planned objective)* Extend validated inference into a Python backend (FastAPI), database (MySQL), and mobile frontend (Flutter/Android) if segmentation accuracy reaches acceptable research benchmarks.

### Current Implementation Scope

All core ML pipeline components—data preprocessing, HarP label registration, 100-subject auditing, z-score normalization, 70/15/15 subject splitting, baseline 3D U-Net experiments (V1 smoke test, V2 `DiceCELoss`, V3 `DiceFocalLoss`), validation threshold testing, held-out test evaluation, and comparison graph generation—are implemented in Python scripts and have produced verifiable checkpoints and metrics. An untracked next-iteration script (`training/train_unet_v4.py`) is drafted locally but has not yet been executed. Backend API, database, and mobile application components remain unimplemented placeholders.

---

## Project Status

| Stage | Status | Details |
|---|---|---|
| Research planning & environment setup | Completed | Python 3.11 virtual environment with CUDA-enabled PyTorch and MONAI verified |
| DICOM-to-NIfTI conversion pilot | Completed (pilot) | 5 MP-RAGE series converted successfully via SimpleITK (`results/dicom_conversion_report.csv`, local) |
| Initial MRI QC & slice plotting | Completed (pilot) | 5 converted series checked (10 files including duplicate UIDs) with zero QC failures |
| ADNI HarP data organization | Completed | 100 matched subjects assembled (`dataset/final/images/` and `dataset/final/labels/`) |
| HarP rigid registration | Completed | 99/100 subjects recorded as `SUCCESS` across summary CSVs (4 + 95); 1 manually tested earlier |
| Z-score normalization | Completed | 100 normalized `float32` NIfTI volumes generated in `dataset/final/normalized_images/` |
| Full 100-subject audit & label QC | Completed | 100/100 passed shape, affine, finiteness, and binary-label checks; 100 QC plots generated |
| Subject-level dataset splitting | Completed | Seeded 70 / 15 / 15 split (`train` / `validation` / `test`) verified with zero subject overlap |
| 3D U-Net V1 smoke test (10 epochs) | Completed | End-to-end training & checkpoint verification (`unet_epoch_1.pth`–`unet_epoch_10.pth`) |
| 3D U-Net V2 baseline (`DiceCELoss`) | Completed | Trained 50 epochs; best validation checkpoint at epoch 45 |
| 3D U-Net V3 baseline (`DiceFocalLoss`) | Completed | Trained 50 epochs (resumed from epoch 37); best validation checkpoint at epoch 36 |
| Validation comparison & threshold test | Completed | V2 vs. V3 evaluated at thresholds `0.3` and `0.5` on `n=15` validation subjects |
| Held-out test evaluation & graphs | Completed | V2 vs. V3 evaluated once at fixed threshold `0.3` on `n=15` test subjects; 5 charts generated |
| Anatomical alignment & registration diagnostics | Ongoing | Scripts created to investigate rigid registration accuracy and label alignment |
| 3D U-Net V4 (`train_unet_v4.py`) | Drafted (untracked, not run) | Adds data augmentation, `64×64×64` patches, `ReduceLROnPlateau`, and CSV logging; no results yet |
| Modular refactor (`models/`, `main.py`, `training/train.py`, `evaluate.py`, `metrics.py`) | Planned | Currently empty placeholder files |
| Documentation stubs (`documentation/*.md`) | Planned | Currently empty placeholder files |
| FastAPI backend, MySQL database & Flutter app | Planned | `app/app.py` is an empty placeholder; mobile/backend work has not started |

### Member-wise and Overall Project Completion

> **Note:** The percentages below are **provisional estimates** reflecting implemented repository milestones (not automatically computed from Git commits or formal assessment, and adjustable by the team). Pipeline completion does **not** imply high segmentation accuracy—current baseline held-out test Dice is **0.1430** (`V2_DiceCE`) / **0.1415** (`V3_DiceFocal`).

| Member | Main Responsibility | Previous Estimate | Provisional Estimate | Basis in Current Repository |
|---|---|---:|---:|---|
| Member 1 | ADNI preprocessing, HarP registration, normalization, dataset split & QC | 60% | **80%** | 100 matched subjects normalized, audited (`100/100 OK`), QC plotted, and split (`70/15/15`, zero overlap); HarP registration alignment refinement still open |
| Member 2 | 3D U-Net, MONAI dataloader, training, validation & diagnostics | 40% | **75%** | V1 (10 ep), V2 (`DiceCELoss`, 50 ep), and V3 (`DiceFocalLoss`, 50 ep) trained end-to-end with checkpoints, sliding-window validation, and diagnostics; modular refactor and improved model still pending |
| Member 3 | Model improvement, tuning, augmentation & segmentation refinement | 0% | **25%** | `DiceFocalLoss` (V3) and threshold analysis (`0.3` vs `0.5`) completed; V4 (`train_unet_v4.py`) drafted (not yet run); registration fix, ROI localization, and tuning pending |
| Member 4 | Final evaluation, comparison, visualization & documentation | 0% | **60%** | Validation & held-out test metrics (`n=15`), 5 tracked charts, 15 local 3-plane test plots, and updated README complete; expanded surface/volume metrics, final report, and optional backend/app integration pending |
| **Overall** | **Average across the four member areas** | **25%** | **60%** | `(80% + 75% + 25% + 60%) ÷ 4 = 60%` |

```mermaid
xychart-beta
    title "Project Completion by Member (Provisional)"
    x-axis ["Member 1", "Member 2", "Member 3", "Member 4", "Overall"]
    y-axis "Completion (%)" 0 --> 100
    bar [80, 75, 25, 60, 60]
```

*Each bar represents estimated milestone completion out of 100% for the ML research pipeline. Overall is the equal-weighted average of the four member estimates. Update these values whenever team milestones change.*

---

## Dataset

This project uses authorized neuroimaging data from two related sources:

1. **Alzheimer's Disease Neuroimaging Initiative (ADNI)** — Structural T1-weighted brain MRI scans, including an initial MP-RAGE DICOM conversion pilot and 100 baseline/reference HarP-release MRI volumes (`HarP_135_final_release_2015`).
2. **EADC-ADNI Harmonized Protocol (HarP)** — Standardized manual hippocampus segmentation masks (`Labels_100_NIFTI_Native_Space`, with corresponding MINC native-space and 35-subject directories stored locally) and reference template files (`mni_icbm152_t1_tal_nlin_asym_09c.nii`, `HarP-prob_L.nii`, `HarP-prob_R.nii`).

### Confirmed Dataset Characteristics

| Property | Early DICOM Pilot (`dataset/nifti/`) | Final Modeling Dataset (`dataset/final/`) |
|---|---|---|
| Subjects / series | 5 MP-RAGE series | **100 matched subjects** |
| Image dimensions | `256 × 256 × 166` | **`197 × 233 × 189`** (all 100 subjects) |
| Voxel spacing (mm) | `~1.016 × 1.016 × 1.2` | **`1.0 × 1.0 × 1.0` isotropic** (all 100 subjects) |
| Orientation (axcodes) | `PIR` | **`RAS`** (all 100 subjects) |
| Image data type | `int16` (raw) | `float32` (z-score normalized) |
| Label format | N/A | Combined binary L+R mask (`uint8`, values `{0, 1}`) |
| Total voxels per volume | `10,878,976` | `8,675,289` |
| Hippocampus foreground voxels | N/A | Min: `2,434` · Max: `7,863` · Mean: `5,366.7` · Median: `5,303.0` |
| Mean foreground fraction | N/A | **`0.0619%`** (~1 : 1,617 foreground-to-background ratio) |
| Label provenance | N/A | Registered combined masks from `preprocessing/harp_registration.py` |

### Subject-Level Dataset Split

Created by [`preprocessing/create_dataset_split.py`](preprocessing/create_dataset_split.py) using `random.seed(42)` and saved to `dataset/final/metadata/train_val_test_split.csv` (gitignored):

| Split | Subjects | Proportion | Purpose |
|---|---:|---:|---|
| Training | 70 | 70% | Model optimization (`RandCropByPosNegLabeld` patches) |
| Validation | 15 | 15% | Checkpointing, model selection, and threshold analysis (`0.3` vs `0.5`) |
| Test | 15 | 15% | Independent held-out evaluation at fixed threshold (`0.3`) |
| **Total** | **100** | **100%** | **Verified zero overlap across splits** |

*Diagnosis labels (CN / MCI / AD), age/sex breakdowns for the exact 100-subject subset, and exact scanner/site distributions are not aggregated in a tracked summary file and are therefore marked unavailable here.*

### Access Restrictions and Privacy Considerations

- ADNI and EADC-ADNI HarP data are subject to Data Use Agreements (DUAs) and controlled access. **Raw MRI scans, registered masks, and model weights are excluded from Git** via `.gitignore` and must never be redistributed publicly.
- Patient/subject-level identifiers, individual scan plots, and local filesystem paths are intentionally omitted from this README.
- All subject-specific CSV audits, alignment plots, and test visualizations remain local and gitignored. *(Note: `idaSearch_10_16_2026 (1).xlsx` is currently tracked in Git; see [Final Verification Notes](#repository-hygiene-notes) if you intend to review or remove it from version control.)*

---

## Methodology

The implemented end-to-end pipeline comprises the following stages:

1. **DICOM-to-NIfTI Conversion** ([`preprocessing/dicom_to_nifti.py`](preprocessing/dicom_to_nifti.py))
   - Discovers DICOM files using `pydicom` (header-only scan), groups slices by `SeriesInstanceUID`, sorts slices via projection onto the slice normal (`ImageOrientationPatient` × `ImagePositionPatient`, falling back to `InstanceNumber`), reconstructs 3D volumes with `SimpleITK.ImageSeriesReader`, writes compressed `.nii.gz` files, validates dimensions/spacing/affine/finiteness with `nibabel`, and exports a CSV report.
2. **Initial MRI Quality Control** ([`preprocessing/image_preprocessing.py`](preprocessing/image_preprocessing.py))
   - Cross-checks readability in both NiBabel and SimpleITK, extracts shape/spacing/origin/orientation/affine determinant metadata, flags NaN/Inf, blank volumes, near-zero variance, and extreme intensity outliers (`p99 / median > 100`), saves a timestamped CSV QC report, and generates central 3-plane slice plots without altering voxel intensities.
3. **HarP Registration and Label Alignment** ([`preprocessing/harp_registration.py`](preprocessing/harp_registration.py))
   - Matches subjects listed in `dataset/metadata/harp_matching_subjects.csv` against ADNI HarP MRI volumes (`HarP_135_final_release_2015`) and native-space left/right HarP masks (`*_L.nii`, `*_R.nii`, excluding CSF masks).
   - Uses SimpleITK rigid registration (`Euler3DTransform` initialized geometrically, Mattes Mutual Information with 50 histogram bins and 2% random sampling, linear interpolation, `RegularStepGradientDescent` with `lr=1.0`, `minStep=0.001`, `100` iterations) aligning a float copy of the **left** mask to the MRI.
   - Resamples both left and right masks onto the MRI grid via nearest-neighbor interpolation and merges them into a single binary mask via `sitk.Maximum`.
   - *Verified provenance:* Cross-checking a sample subject confirmed `dataset/final/labels/*_hippocampus.nii.gz` matches `results/registration_test/*/*_combined_hippocampus_registered.nii.gz` voxel-for-voxel. *(Known methodological limitation discussed in [Challenges and Limitations](#challenges-and-limitations).)*
4. **Geometry, Label, and Intensity Verification**
   - [`preprocessing/check_final_geometry.py`](preprocessing/check_final_geometry.py): verifies shape and voxel spacing match across MRI-label pairs.
   - [`preprocessing/check_final_labels.py`](preprocessing/check_final_labels.py): confirms labels are non-empty binary `{0, 1}` masks and computes foreground voxel counts.
   - [`evaluation/audit_all_subjects.py`](evaluation/audit_all_subjects.py): runs a full 100-subject audit checking shape match, affine match (`atol=1e-4`), finiteness, binary values, non-empty foreground, and intensity ranges.
   - [`preprocessing/generate_label_qc_all.py`](preprocessing/generate_label_qc_all.py): generates 3-plane centroid overlay QC PNGs for all 100 subjects.
   - [`evaluation/verify_anatomical_alignment.py`](evaluation/verify_anatomical_alignment.py) and [`evaluation/compare_registration_methods.py`](evaluation/compare_registration_methods.py): inspect canonical orientation alignment and compare Identity, Geometry-initialized, and Rigid-registered transforms.
5. **Intensity Normalization**
   - Two normalization scripts exist in the repository:
     - [`preprocessing/preprocess_mri.py`](preprocessing/preprocess_mri.py): SHA-256 duplicate detection and nonzero `1st–99th` percentile min-max scaling to `[0, 1]` on `dataset/nifti/` → `dataset/preprocessed/` (used in the earlier preprocessing pipeline).
     - [`preprocessing/normalize_mri.py`](preprocessing/normalize_mri.py): **nonzero-voxel z-score normalization** (`(x - mean) / std` over voxels `> 0`, background set to `0`, saved as `float32`) on `dataset/final/images/` → `dataset/final/normalized_images/`. **This z-score dataset is what all 3D U-Net training and evaluation scripts consume.**
   - Across the 70 training subjects (`evaluation/intensity_diagnostics/training_intensity_report.csv`, local), global volume means are `~0.0`, intensity ranges span `-1.25` to `22.75`, hippocampal foreground mean intensity is `1.11 ± 0.37`, and background mean is `-0.0007`.
6. **Dataset Splitting** ([`preprocessing/create_dataset_split.py`](preprocessing/create_dataset_split.py) & [`preprocessing/verify_dataset_split.py`](preprocessing/verify_dataset_split.py))
   - Performs a reproducible, seeded (`seed=42`) 70/15/15 subject-level split and verifies zero overlap between train, validation, and test sets.
7. **Patch-Based 3D Training**
   - Full `197 × 233 × 189` volumes exceed the 4 GB VRAM capacity for 3D backpropagation. Training scripts therefore use MONAI's `CacheDataset` (`cache_rate=0.2`, `num_workers=0`) and `RandCropByPosNegLabeld` to extract class-balanced `96 × 96 × 96` 3D patches (`pos=4, neg=1`, `image_threshold=0`), with `batch_size=1` and `num_samples=1` (V1) or `2` (V2, V3).
   - Drafted V4 reduces patches to `64 × 64 × 64` with `num_samples=4`, adds `SpatialPadd`, flips (`RandFlipd`), intensity scaling/shifting augmentations, gradient clipping, and `ReduceLROnPlateau`.
8. **Validation and Held-Out Evaluation**
   - Uses full-volume `monai.inferers.sliding_window_inference` (`roi_size=(96, 96, 96)`, `sw_batch_size=1`, `overlap=0.25`).
   - [`evaluation/compare_baseline_models.py`](evaluation/compare_baseline_models.py) evaluates V2 and V3 on the 15 validation subjects at softmax foreground probability thresholds `0.3` and `0.5` across Dice, Precision, Recall, and IoU.
   - [`evaluation/evaluate_final_test.py`](evaluation/evaluate_final_test.py) evaluates V2 and V3 once on the 15 held-out test subjects using threshold `0.3`, chosen strictly from validation performance.

---

## System Architecture

### End-to-End Pipeline Flowchart

The Mermaid diagram below reflects the **actual implemented research pipeline** and clearly separates the planned application layer.

```mermaid
flowchart TB
    subgraph ACQ["1. Authorized Data Sources"]
        A1["ADNI T1-weighted MRI<br/>(DICOM Pilot & HarP-135 NIfTI)"]
        A2["EADC-ADNI HarP Masks<br/>(Native-Space L/R Labels)"]
    end

    subgraph PREP["2. Preprocessing, Registration & QC (Python)"]
        B1["DICOM-to-NIfTI Conversion<br/>preprocessing/dicom_to_nifti.py"]
        B2["Initial QC & 3-Plane Plots<br/>preprocessing/image_preprocessing.py"]
        B3["HarP Rigid Registration<br/>preprocessing/harp_registration.py<br/>(SimpleITK Euler3D + MMI)"]
        B4["Final Paired Dataset (n=100)<br/>197×233×189, 1mm³, RAS"]
        B5["Z-Score Normalization<br/>preprocessing/normalize_mri.py"]
        B6["Geometry, Label & Full Audit<br/>check_final_*.py / audit_all_subjects.py"]
        B7["Subject-Level Split (70/15/15)<br/>preprocessing/create_dataset_split.py<br/>(seed=42, zero overlap)"]
    end

    subgraph TRAIN["3. 3D U-Net Training (PyTorch / MONAI)"]
        C1["CacheDataset + RandCropByPosNegLabeld<br/>(96×96×96 patches, pos:neg = 4:1)"]
        C2["MONAI 3D U-Net<br/>channels: 16-32-64-128<br/>1.19M parameters"]
        C3["Experiments<br/>V1: 10 ep Smoke Test (DiceCE)<br/>V2: 50 ep (DiceCELoss)<br/>V3: 50 ep (DiceFocalLoss)"]
        C4["Checkpoints (.pth, local)<br/>results/training_v2, training_v3"]
    end

    subgraph EVAL["4. Inference & Evaluation (Python)"]
        D1["Sliding-Window Inference<br/>roi=(96,96,96), overlap=0.25"]
        D2["Validation Comparison<br/>compare_baseline_models.py<br/>(n=15, thresholds 0.3 & 0.5)"]
        D3["Held-Out Test Evaluation<br/>evaluate_final_test.py<br/>(n=15, fixed threshold 0.3)"]
        D4["Metrics & Comparison Charts<br/>Dice, IoU, Precision, Recall<br/>generate_comparison_graphs.py"]
    end

    subgraph PLAN["5. Planned Extensions (Not Yet Implemented)"]
        E1["V4 Training (drafted, not run)<br/>training/train_unet_v4.py"]
        E2["FastAPI Backend + MySQL +<br/>Flutter Android App"]
    end

    A1 --> B1 --> B2
    A1 --> B3
    A2 --> B3
    B3 --> B4 --> B5 --> B6 --> B7
    B7 -->|"train (70)"| C1 --> C2 --> C3 --> C4
    B7 -->|"val (15)"| D2
    B7 -->|"test (15)"| D3
    C4 --> D1 --> D2
    D1 --> D3 --> D4
    C3 -.-> E1
    D4 -.-> E2
```

### Implemented 3D U-Net Architecture

All implemented training and evaluation scripts share the identical MONAI `UNet` backbone (`monai.networks.nets.UNet`):

| Parameter | Value |
|---|---|
| Spatial dimensions | `3` (volumetric 3D convolutions) |
| Input channels | `1` (single-channel T1-weighted MRI) |
| Output channels | `2` (background `0`, combined hippocampus `1`) |
| Feature channels | `(16, 32, 64, 128)` |
| Downsampling strides | `(2, 2, 2)` |
| Residual units per level (`num_res_units`) | `2` |
| Total trainable parameters | **`1,186,765`** (~1.19M) |
| Checkpoint file size (with optimizer state) | `~14.30 MB` |
| Inference mode | `sliding_window_inference` with `roi_size=(96, 96, 96)`, `sw_batch_size=1`, `overlap=0.25` (drafted V4 uses `roi_size=(64, 64, 64)`, `overlap=0.5`, `mode="gaussian"`) |

---

## Technology Stack

### Verified Installed Environment (`.venv`)

| Category | Technology | Verified Version | Purpose |
|---|---|---|---|
| Language | Python | `3.11.0` | Preprocessing, registration, training, evaluation |
| Deep learning | PyTorch (CUDA 12.8) | `2.11.0+cu128` | Tensor computation, optimization, GPU training |
| Medical DL framework | MONAI | `1.6.1` | 3D U-Net, `CacheDataset`, transforms, losses, sliding-window inference |
| Medical I/O & registration | SimpleITK | `2.5.6` | DICOM series reconstruction, rigid registration, resampling |
| Neuroimaging I/O | NiBabel | `5.4.2` | NIfTI loading/saving, header/affine inspection |
| DICOM parsing | pydicom | `3.0.2` | DICOM header discovery and metadata reading |
| Scientific computing | NumPy | `2.4.6` | Array math, normalization, metric computation |
| Tabular data | Pandas | `3.0.6` | Metadata handling, CSV evaluation summaries |
| Visualization | Matplotlib | `3.11.2` | Slice QC overlays, comparison bar charts |
| ML utilities | scikit-learn | `1.9.1` | Listed in environment requirements |
| Spreadsheet support | openpyxl | `3.1.5` (`requirements_gpu.txt`) | Reading ADNI Excel exports |
| Tooling | Git, GitHub, VS Code, PowerShell | — | Version control and Windows development workflow |

### Verified Local Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Dedicated VRAM | `4.0 GB` |
| OS / Shell | Windows / PowerShell |

### Planned / Not Yet Implemented Technologies

- **FastAPI** (Python REST API backend for model inference)
- **MySQL** (relational database for accounts, scan metadata, and reports)
- **Flutter / Dart / Android Studio** (Android mobile client)

---

## Repository Structure

> Virtual environments (`.venv/`), caches (`__pycache__/`), `.git/`, raw/processed MRI volumes (`dataset/`), checkpoints (`*.pth`), and subject-level visualizations/CSVs are excluded from the tree or gitignored.

```text
Alzheimer-Hippocampus-Segmentation/
├── check_harp_dimensions.py          # Quick shape/spacing/orientation check for sample HarP files
├── check_original_and_labels.py      # Inspect affine/orientation of native-space L/R/CSF masks
├── compare_harp_geometry.py          # Compare HarP-135 MRI vs label geometry and affines
├── inspect_harp_labels.py            # Check unique values and affines of sample label files
├── main.py                           # (placeholder - empty)
├── requirements.txt                  # Partial CPU dependency freeze (missing monai/pydicom)
├── requirements_gpu.txt              # Full GPU dependency freeze matching CUDA 12.8 training env
├── requirements_cpu_backup.txt       # Full CPU dependency freeze backup
├── .gitignore                        # Excludes datasets, weights, venv, and subject-level outputs
├── README.md                         # Project documentation
├── app/
│   └── app.py                        # (placeholder - empty)
├── documentation/
│   ├── dataset_statistics.md         # (placeholder - empty)
│   ├── preprocessing_report.md       # (placeholder - empty)
│   └── project_notes.md              # (placeholder - empty)
├── models/
│   ├── model_config.py               # (placeholder - empty)
│   └── unet.py                       # (placeholder - empty)
├── preprocessing/
│   ├── dicom_to_nifti.py             # DICOM series discovery, sorting & NIfTI conversion
│   ├── image_preprocessing.py        # NIfTI QC checks, CSV report & 3-plane slice plots
│   ├── preprocess_mri.py             # SHA-256 deduplication & p1–p99 normalization (earlier stage)
│   ├── preprocess_mri_backup.py      # Backup copy of earlier preprocessing script
│   ├── harp_registration.py          # SimpleITK rigid registration of HarP L/R masks to MRI
│   ├── normalize_mri.py              # Nonzero z-score normalization (used for final dataset)
│   ├── create_dataset_split.py       # Seeded 70/15/15 subject-level split (seed=42)
│   ├── verify_dataset_split.py       # Overlap check across train/validation/test splits
│   ├── check_final_geometry.py       # Verify image-label shape & voxel spacing match
│   ├── check_final_labels.py         # Verify binary {0,1} masks & foreground counts
│   ├── check_label_locations.py      # Label bounding-box / location diagnostics
│   ├── check_patch_balance.py        # Foreground fraction check for 96³ positive patches
│   ├── generate_label_qc_all.py      # 3-plane centroid overlay QC PNGs for all 100 subjects
│   ├── inspect_mri_intensity.py      # Raw intensity statistics across final images
│   ├── verify_nifti.py               # Verify readability of converted NIfTI volumes
│   ├── verify_normalized_mri.py      # Verify normalized MRI files & headers
│   ├── visualize_mri.py              # Orthogonal MRI slice visualization helper
│   ├── test_unet_dataloader.py       # Smoke test for MONAI CacheDataset & 3D patch loading
│   ├── dataset_split.py              # (placeholder - empty)
│   ├── mask_preparation.py           # (placeholder - empty)
│   ├── normalization.py              # (placeholder - empty)
│   └── resampling.py                 # (placeholder - empty)
├── training/
│   ├── train_unet.py                 # V1 smoke-test training (10 epochs, DiceCELoss)
│   ├── train_unet_backup.py          # Backup copy of V1 training script
│   ├── train_unet_v2.py              # V2 baseline (50 epochs, DiceCELoss, argmax/0.5 val)
│   ├── train_unet_v3.py              # V3 baseline (50 epochs, DiceFocalLoss, thr=0.3 val)
│   ├── resume_unet_v3.py             # Resume V3 training from results/training_v3/latest.pth
│   ├── train_unet_v4.py              # V4 draft (untracked, not yet run: 64³, aug, scheduler)
│   ├── validate_unet.py              # Sliding-window Dice validation for V1 epoch 10
│   ├── evaluate_best_model.py        # Per-subject validation Dice for V2 best_model.pth
│   ├── test_thresholds.py            # Validation threshold sweep [0.3, 0.4, 0.5, 0.6, 0.7] on V2
│   ├── diagnose_predictions.py       # Voxel counts & mean foreground prob diagnostics (V1)
│   ├── compare_train_val.py          # Compare V2 predictions on 1 train vs 1 val subject
│   ├── check_alignment.py            # Verify image/label shape, affine & intensities (2 subjects)
│   ├── check_best_model.py           # Dummy-tensor forward pass sanity check for V2 checkpoint
│   ├── visualize_prediction.py       # Single-subject slice overlay plot for V2
│   ├── train.py                      # (placeholder - empty)
│   ├── evaluate.py                   # (placeholder - empty)
│   └── metrics.py                    # (placeholder - empty)
├── evaluation/
│   ├── audit_all_subjects.py         # Full 100-subject geometry, affine, finiteness & label audit
│   ├── check_dataset.py              # Quick sanity inspection of 1 subject per split
│   ├── check_crop_sampling.py        # Patch sampling diagnostic script
│   ├── check_intensity.py            # Training-set intensity diagnostics (fg vs bg)
│   ├── inspect_minc_headers.py       # Inspect native MINC vs NIfTI label headers
│   ├── inspect_native_headers.py     # Inspect native NIfTI MRI & label headers
│   ├── compare_registration_methods.py # Compare Identity vs Geometry vs Rigid registration
│   ├── verify_anatomical_alignment.py  # Canonical RAS 3-plane alignment QC (5 train subjects)
│   ├── test_gpu_memory.py            # CUDA AMP VRAM benchmark for 48³, 64³ & 96³ patches
│   ├── compare_baseline_models.py    # Validation comparison of V2 & V3 (thr=0.3 & 0.5)
│   ├── evaluate_final_test.py        # Held-out test evaluation of V2 & V3 (n=15, thr=0.3)
│   ├── generate_comparison_graphs.py # Generates 5 tracked test-result PNG bar charts
│   ├── visualize_3planes.py          # 3-plane ground-truth/prediction comparison helper
│   ├── visualize_baseline.py         # Single-subject V2 vs V3 comparison plot
│   ├── visualize_final_test.py       # 3-plane comparison plots for all 15 test subjects
│   ├── baseline_comparison/
│   │   ├── summary_metrics.csv       # Tracked validation summary metrics (V2 & V3)
│   │   └── subject_metrics.csv       # (gitignored) per-subject validation metrics
│   └── final_test_results/
│       ├── test_summary_metrics.csv  # Tracked held-out test summary metrics (n=15)
│       ├── test_subject_metrics.csv  # (gitignored) per-subject test metrics
│       ├── graphs/                   # Tracked comparison bar charts (5 PNGs)
│       └── visualizations/           # (gitignored) 15 subject 3-plane comparison PNGs
├── dataset/                          # (gitignored) ADNI downloads, HarP masks, final volumes & splits
└── results/                          # (mostly gitignored) checkpoints, QC plots & registration outputs
```

---

## Installation and Setup

### Prerequisites

- **OS:** Windows 10/11 (PowerShell) — Linux/macOS compatible with minor path separator adjustments (note: several scripts use Windows raw backslash paths like `r"dataset\final\..."`).
- **Python:** `3.11.0` (verified in project environment).
- **GPU (recommended for training):** NVIDIA GPU with CUDA 12.8-compatible drivers (verified on 4.0 GB RTX 3050 Laptop GPU; CPU inference works for evaluation).
- **Authorized Data:** Approved access to ADNI and EADC-ADNI HarP datasets.

### 1. Clone the Repository

```powershell
git clone https://github.com/minnachirakkal775-bot/Alzheimer-Hippocampus-Segmentation.git
cd Alzheimer-Hippocampus-Segmentation
```

### 2. Create and Activate a Python Virtual Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install Dependencies

> **Important:** Use `requirements_gpu.txt` (or `requirements_cpu_backup.txt` for CPU-only) rather than `requirements.txt`. The current `requirements.txt` omits `monai`, `pydicom`, and `openpyxl`, and `requirements.txt` is encoded as UTF-16LE.

For CUDA 12.8 GPU systems (matching the verified training environment):

```powershell
pip install -r requirements_gpu.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

For CPU-only environments:

```powershell
pip install -r requirements_cpu_backup.txt
```

### 4. Verify CUDA Configuration

```powershell
python -c "import torch, monai; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('MONAI:', monai.__version__)"
```

Expected output on a CUDA-enabled machine matches `PyTorch: 2.11.0+cu128 CUDA: True` and `MONAI: 1.6.1`.

### 5. Prepare Local Data Directories

Because medical datasets are gitignored, place your authorized files under the following layout relative to the repository root before running preprocessing or training:

```text
dataset/
├── adni_downloads/
│   ├── ADNI/                                    # Subject folders with HarP_135_final_release_2015 NIfTIs
│   └── HarP_Template/                           # MNI152 template and HarP probability maps
├── harp_labels/
│   └── Labels_100_NIFTI_Native_Space/           # ADNI_*_L.nii and ADNI_*_R.nii labels
├── metadata/
│   └── harp_matching_subjects.csv               # Authorized subject ID list
└── final/
    ├── images/                                  # <SUBJECT>_MRI.nii (100 volumes)
    ├── labels/                                  # <SUBJECT>_hippocampus.nii.gz (100 binary masks)
    ├── normalized_images/                       # Generated by preprocessing/normalize_mri.py
    └── metadata/                                # train_val_test_split.csv (generated)
```

---

## How to Run the Project

Run all commands from the repository root with `.venv` activated.

### Core End-to-End Pipeline

#### 1. *(Optional / Pilot)* DICOM-to-NIfTI Conversion & Initial QC

> Before running `dicom_to_nifti.py`, update `DICOM_ROOT` inside the script to point to your local authorized DICOM directory.

```powershell
python preprocessing/dicom_to_nifti.py
python preprocessing/image_preprocessing.py
python preprocessing/preprocess_mri.py
```

#### 2. HarP Label Registration

Registers native-space HarP left/right masks onto the ADNI HarP MRI grid and writes combined masks and transforms to `results/registration_test/`:

```powershell
python preprocessing/harp_registration.py
```

*(Note: After assembling the 100 paired MRI and registered label files in `dataset/final/images/` and `dataset/final/labels/`, proceed to normalization.)*

#### 3. Z-Score Intensity Normalization

```powershell
python preprocessing/normalize_mri.py
```

Generates 100 `float32` normalized volumes in `dataset/final/normalized_images/`.

#### 4. Subject-Level Dataset Split (70 / 15 / 15)

```powershell
python preprocessing/create_dataset_split.py
```

Outputs `dataset/final/metadata/train_val_test_split.csv` with `seed=42`.

#### 5. Model Training

```powershell
# V1: 10-epoch smoke test (DiceCELoss, results/training/)
python training/train_unet.py

# V2: 50-epoch baseline (DiceCELoss, results/training_v2/)
python training/train_unet_v2.py

# V3: 50-epoch baseline (DiceFocalLoss, results/training_v3/)
python training/train_unet_v3.py

# Optional: resume V3 from results/training_v3/latest.pth
python training/resume_unet_v3.py

# V4 (drafted, untracked, not yet executed; results/training_v4/)
python training/train_unet_v4.py
```

#### 6. Validation & Threshold Comparison

```powershell
# Compare V2 and V3 on validation set (n=15) at thresholds 0.3 and 0.5
python evaluation/compare_baseline_models.py

# Sweep thresholds [0.3, 0.4, 0.5, 0.6, 0.7] on V2 best checkpoint
python training/test_thresholds.py
```

#### 7. Held-Out Test Evaluation & Comparison Charts

```powershell
# Evaluate V2 and V3 on independent test set (n=15) at fixed threshold 0.3
python evaluation/evaluate_final_test.py

# Generate bar charts from evaluation/final_test_results/test_summary_metrics.csv
python evaluation/generate_comparison_graphs.py

# Generate 3-plane test comparison PNGs (local, gitignored)
python evaluation/visualize_final_test.py
```

### Optional Verification, Diagnostics & QC Scripts

| Script | Command | Purpose |
|---|---|---|
| Full 100-subject audit | `python evaluation/audit_all_subjects.py` | Verifies shapes, affines, finiteness, binary labels, and intensities |
| Geometry check | `python preprocessing/check_final_geometry.py` | Checks image/label shapes and voxel spacings |
| Label check | `python preprocessing/check_final_labels.py` | Checks binary `{0, 1}` values and foreground counts |
| Split overlap check | `python preprocessing/verify_dataset_split.py` | Confirms zero subject leakage across splits |
| Patch balance check | `python preprocessing/check_patch_balance.py` | Measures foreground fraction in 20 positive `96³` patches |
| DataLoader smoke test | `python preprocessing/test_unet_dataloader.py` | Verifies MONAI `CacheDataset` tensor shapes and dtypes |
| Label QC overlays (100) | `python preprocessing/generate_label_qc_all.py` | Generates 3-plane centroid overlays in `results/label_qc_all/` |
| Anatomical alignment QC | `python evaluation/verify_anatomical_alignment.py` | Canonical RAS zoomed overlays for 5 training subjects |
| Registration comparison | `python evaluation/compare_registration_methods.py` | Compares Identity vs. Geometry vs. Rigid transform on 1 subject |
| Training intensity stats | `python evaluation/check_intensity.py` | Summarizes foreground vs. background normalized intensities |
| GPU VRAM benchmark | `python evaluation/test_gpu_memory.py` | Tests AMP memory usage for `48³`, `64³`, and `96³` patches |
| V1 validation & diagnostics | `python training/validate_unet.py` / `python training/diagnose_predictions.py` | Dice scoring and probability stats for `unet_epoch_10.pth` |
| V2 checkpoint sanity check | `python training/check_best_model.py` | Runs dummy tensor forward pass on V2 `best_model.pth` |
| V2 per-subject validation | `python training/evaluate_best_model.py` | Prints per-subject validation Dice for V2 (argmax) |
| Train vs. Val quick check | `python training/compare_train_val.py` | Compares V2 on 1 train vs. 1 validation subject |

---

## Model Training Configuration

All experiments use the same MONAI 3D `UNet` (`spatial_dims=3`, `in_channels=1`, `out_channels=2`, `channels=(16, 32, 64, 128)`, `strides=(2, 2, 2)`, `num_res_units=2`, **1,186,765 parameters**) trained on z-score normalized volumes (`197 × 233 × 189`) from the 70-subject training split.

| Hyperparameter / Setting | V1 (Smoke Test) | V2 (`V2_DiceCE`) | V3 (`V3_DiceFocal`) | V4 (Draft — Not Yet Run) |
|---|---|---|---|---|
| Script | [`train_unet.py`](training/train_unet.py) | [`train_unet_v2.py`](training/train_unet_v2.py) | [`train_unet_v3.py`](training/train_unet_v3.py) (+ [`resume_unet_v3.py`](training/resume_unet_v3.py)) | [`train_unet_v4.py`](training/train_unet_v4.py) *(untracked)* |
| Execution status | Completed (10 epochs) | Completed (50 epochs) | Completed (50 epochs) | Not yet executed |
| Input patch size | `96 × 96 × 96` | `96 × 96 × 96` | `96 × 96 × 96` | `64 × 64 × 64` |
| Patch sampling (`pos:neg`) | `4 : 1`, `num_samples=1` | `4 : 1`, `num_samples=2` | `4 : 1`, `num_samples=2` | `4 : 1`, `num_samples=4` |
| Data augmentation | None | None | None | `SpatialPadd`, `RandFlipd` (axis 0, `p=0.5`), `RandScaleIntensityd` (`±0.1`, `p=0.5`), `RandShiftIntensityd` (`±0.1`, `p=0.5`) |
| `batch_size` (subjects/step) | `1` (`CacheDataset`, `cache_rate=0.2`) | `1` (`CacheDataset`, `cache_rate=0.2`) | `1` (`CacheDataset`, `cache_rate=0.2`) | `1` (1 crop stepped at a time) |
| Loss function | `DiceCELoss(to_onehot_y=True, softmax=True)` | `DiceCELoss(to_onehot_y=True, softmax=True)` | `DiceFocalLoss(to_onehot_y=True, softmax=True, gamma=2.0)` | `DiceFocalLoss(include_background=False, to_onehot_y=True, softmax=True, gamma=2.0)` |
| Optimizer | `Adam` | `Adam` | `Adam` | `Adam` |
| Learning rate | `1e-4` (fixed) | `1e-4` (fixed) | `1e-4` (fixed) | `1e-4` + `ReduceLROnPlateau(mode="max", factor=0.5, patience=5)` |
| Gradient clipping | None | None | None | `max_norm=5.0` |
| Epochs configured | `10` | `50` | `50` | `50` |
| Validation inference | Separate script (`validate_unet.py`) | `overlap=0.25`, `argmax` (~thr `0.5`) | `overlap=0.25`, thr `0.3` | `overlap=0.5`, `mode="gaussian"`, thr `0.3` |
| Random seed | Not set | Not set | Not set | `set_determinism(seed=42)` |
| Best checkpoint epoch | N/A (`unet_epoch_10.pth` final) | **Epoch 45** | **Epoch 36** | N/A |
| Final train loss (stored) | Ep 1: `1.3503` · Ep 10: `0.6433` | Best (ep 45): `0.3510` · Ep 50: `0.3293` | Best (ep 36): `0.3716` · Ep 50: `0.3099` | N/A |
| Checkpoint directory | `results/training/` | `results/training_v2/` | `results/training_v3/` | `results/training_v4/` (not created) |

*Note: Full epoch-by-epoch training curves were not logged to CSV for V1–V3; only checkpoint-stored values (`epoch`, `loss`, `val_dice`) are available.*

---

## Results and Evaluation

### 1. Data Preparation & Audit Verification

- **DICOM Conversion Pilot** (`results/dicom_conversion_report.csv`, local): 5/5 MP-RAGE series converted successfully (`256 × 256 × 166`, `1.01562 × 1.01562 × 1.2 mm`, 0 errors).
- **Initial QC Run** (`results/preprocessing_qc_report_20261014_065735.csv`, local): 10/10 files in `dataset/nifti/` (5 unique scans plus 5 duplicate-UID files) returned `PASS` with 0 NaN/Inf values.
- **HarP Registration**: `results/registration_test/four_subject_registration_summary.csv` (4/4 `SUCCESS`) and `remaining_95_registration_summary.csv` (95/95 `SUCCESS`) confirm 99 logged registrations succeeded with non-empty left/right/combined masks; 1 earlier manually tested subject (`ALREADY_TESTED` set of 5 in `harp_registration.py`) is not included in the two summary CSVs.
- **Full 100-Subject Audit** (`evaluation/all_subjects_audit.csv`, local): **100/100 subjects passed (`OK`)** — `100%` shape match (`197 × 233 × 189`), `100%` affine match (`atol=1e-4`), `100%` finite values, `100%` binary `{0, 1}` labels, and `100%` zero overlap across splits.

### 2. V1 Smoke-Test Training (10 Epochs)

V1 (`training/train_unet.py`) verified end-to-end execution: training loss dropped from `1.3503` (epoch 1) to `0.6433` (epoch 10). The previous README noted an approximate validation Dice of `0.0031` for this early 10-epoch run; no standalone CSV evaluation log for V1 is stored in the repository.

### 3. Validation Results & Threshold Comparison (`n = 15` Validation Subjects)

Evaluated via [`evaluation/compare_baseline_models.py`](evaluation/compare_baseline_models.py). Source: [`evaluation/baseline_comparison/summary_metrics.csv`](evaluation/baseline_comparison/summary_metrics.csv) (means) and local `subject_metrics.csv` (median/min/max/std).

| Model (Checkpoint Epoch) | Threshold | Mean Dice | Median Dice | Min–Max Dice | Std Dice | Mean Precision | Mean Recall | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V2_DiceCE** (ep 45) | **0.3** | **0.1336** | 0.1545 | 0.0000–0.2830 | 0.0920 | 0.1011 | **0.2059** | **0.0740** |
| **V2_DiceCE** (ep 45) | 0.5 | 0.1244 | 0.1181 | 0.0000–0.2693 | 0.0889 | 0.1130 | 0.1461 | 0.0686 |
| **V3_DiceFocal** (ep 36) | 0.3 | 0.1096 | 0.1025 | 0.0000–0.3016 | 0.1009 | 0.1090 | 0.1179 | 0.0609 |
| **V3_DiceFocal** (ep 36) | 0.5 | 0.0942 | 0.0868 | 0.0000–0.2892 | 0.0990 | **0.1236** | 0.0828 | 0.0522 |

*Key observation:* Lowering the probability threshold from `0.5` to `0.3` improved Mean Dice, Mean Recall, and Mean IoU for both models at a modest Precision cost. Consequently, threshold `0.3` was locked prior to held-out test evaluation. *(Outputs of the broader `[0.3, 0.4, 0.5, 0.6, 0.7]` sweep in `training/test_thresholds.py` are not saved to a CSV file and are therefore not tabulated here.)*

Note also that both V2 and V3 peaked before epoch 50 (`val_dice` dropped from `0.1244` at ep 45 to `0.0698` at ep 50 for V2, and from `0.1096` at ep 36 to `0.0854` at ep 50 for V3), indicating validation instability and/or overfitting under the unaugmented baseline setup.

### 4. Independent Held-Out Test Results (`n = 15` Test Subjects, Fixed Threshold `0.3`)

Evaluated strictly once via [`evaluation/evaluate_final_test.py`](evaluation/evaluate_final_test.py) with no test-set tuning. Source: [`evaluation/final_test_results/test_summary_metrics.csv`](evaluation/final_test_results/test_summary_metrics.csv) (means) and local `test_subject_metrics.csv` (median/min/max/std).

| Model (Checkpoint Epoch) | Threshold | Test `n` | Mean Dice | Median Dice | Min–Max Dice | Std Dice | Mean Precision | Mean Recall | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V2_DiceCE** (ep 45) | 0.3 | 15 | **0.1430** | 0.1236 | 0.0554–0.2847 | 0.0660 | 0.1067 | **0.2377** | 0.0783 |
| **V3_DiceFocal** (ep 36) | 0.3 | 15 | 0.1415 | **0.1283** | 0.0002–0.3057 | 0.0982 | **0.1178** | 0.1863 | **0.0790** |

### 5. Tracked Evaluation Visualizations

The following comparison charts are generated by [`evaluation/generate_comparison_graphs.py`](evaluation/generate_comparison_graphs.py) from `test_summary_metrics.csv` and tracked directly in this repository:

![Overall Model Performance Comparison on Held-Out Test Set](evaluation/final_test_results/graphs/overall_model_comparison.png)

| Dice Score | IoU |
|---|---|
| ![Mean Dice Comparison](evaluation/final_test_results/graphs/mean_dice_comparison.png) | ![Mean IoU Comparison](evaluation/final_test_results/graphs/mean_iou_comparison.png) |

| Precision | Recall |
|---|---|
| ![Mean Precision Comparison](evaluation/final_test_results/graphs/mean_precision_comparison.png) | ![Mean Recall Comparison](evaluation/final_test_results/graphs/mean_recall_comparison.png) |

*Additional qualitative outputs generated locally (excluded from Git for privacy/size):*
- `evaluation/final_test_results/visualizations/` — 15 per-subject 3-plane ground-truth vs. V2 vs. V3 contour plots.
- `evaluation/anatomical_alignment/` — 5 zoomed canonical RAS alignment verification plots.
- `evaluation/registration_diagnostics/` — 1 Identity vs. Geometry vs. Rigid registration comparison plot.
- `results/label_qc_all/` — 100 per-subject label centroid overlay QC plots.
- `results/training_v2/prediction_visualization.png` and `evaluation/visualizations/` — baseline overlay plots.

### 6. Honest Assessment of Performance

- Mean held-out test Dice of **0.1430** (`V2_DiceCE`) and **0.1415** (`V3_DiceFocal`) are **substantially below** published state-of-the-art hippocampal segmentation benchmarks (typically 0.80–0.90+ on cleanly aligned datasets).
- `V2_DiceCE` achieved lower variance (`std=0.0660` vs. `0.0982`) and higher Recall (`0.2377` vs. `0.1863`), avoiding near-zero collapse (minimum test Dice `0.0554` vs. `0.0002` for V3).
- `V3_DiceFocal` achieved slightly higher Precision (`0.1178`), IoU (`0.0790`), and median Dice (`0.1283`), but exhibited higher subject-to-subject instability.
- Training loss decreased reliably (~`0.31–0.37`) while validation and test Dice remained low (~`0.11–0.14`), strongly suggesting **domain/optimization bottlenecks beyond loss weighting alone**—most notably label-registration quality, lack of spatial/intensity augmentation, extreme foreground rarity, and limited training epochs/capacity without ROI localization.

---

## Challenges and Limitations

1. **Label Registration and Alignment Methodology** — [`preprocessing/harp_registration.py`](preprocessing/harp_registration.py) aligns a binary *left hippocampus mask* directly against a grayscale whole-brain T1-weighted MRI using Mattes Mutual Information rigid registration, then applies the same transform to both left and right masks. Because a sparse binary mask contains minimal intensity/structural contrast compared to a full brain MRI, rigid registration may converge to suboptimal anatomical locations. This is under active investigation via `evaluation/compare_registration_methods.py` and `evaluation/verify_anatomical_alignment.py`.
2. **Extreme Foreground–Background Class Imbalance** — Across the 100 standardized `197 × 233 × 189` volumes, hippocampus voxels average `5,366.7` out of `8,675,289` (**0.0619%**, ~1:1,617 ratio). Even with `pos=4, neg=1` crop sampling, sparse targets make optimization highly sensitive to background false positives and unstable gradients.
3. **Small Dataset Size** — Only 100 subjects (70 train, 15 validation, 15 test) are available in the final cohort. With high inter-subject anatomical variability and Alzheimer's-related atrophy, 70 training scans limit generalization without strong data augmentation, transfer learning, or cross-validation.
4. **Hardware and Memory Constraints** — Training on a 4.0 GB VRAM laptop GPU forces `batch_size=1`, `num_workers=0`, `cache_rate=0.2`, and patch-based training (`96³`), preventing full-volume convolutions, larger batch normalization statistics, or deeper high-capacity networks without gradient accumulation / mixed precision.
5. **MRI Variability and Normalization Artifacts** — Although z-score normalization centers nonzero voxels around `0`, maximum normalized intensities reach `22.75` due to extreme high-intensity outliers (no percentile clipping prior to z-scoring in `normalize_mri.py`).
6. **Loss of Laterality Information** — Left and right hippocampus labels are merged into a single binary class (`{0, 1}`), preventing separate left/right hippocampal volume calculations or hemispheric asymmetry analysis.
7. **Evaluation Scope Limitations** — Surface-based metrics (e.g., Hausdorff Distance 95th percentile, Average Surface Distance), volumetric correlation/error, and statistical significance tests between V2 and V3 are not yet computed. V4 has not yet been executed or evaluated.
8. **Lack of Clinical Diagnostic Validity** — Hippocampus segmentation alone does not diagnose Alzheimer's disease or distinguish AD stages, and no clinical or external-cohort validation has been performed.
9. **Incomplete Application Stack** — Placeholder modules (`models/`, `app/app.py`, `main.py`, `training/train.py`, `training/evaluate.py`, `training/metrics.py`, `documentation/*.md`) and planned FastAPI/MySQL/Flutter components are not yet implemented.

---

## Future Improvements

All items below are **proposed future work**, not completed features:

1. **Audit and Fix HarP Label Alignment *(Highest Priority)*** — Verify native-space vs. MNI-space HarP label alignment; register the *subject MRI* (or native-space MRI) rather than a binary mask, or use official pre-aligned MNI/HarP pairs confirmed visually across all 100 subjects.
2. **Execute and Benchmark V4 Training** — Run [`training/train_unet_v4.py`](training/train_unet_v4.py) with `64³` patches, spatial/intensity augmentations, `include_background=False`, `ReduceLROnPlateau`, gradient clipping, Gaussian sliding-window overlap, and full CSV epoch logging. Consider enabling mixed precision (`torch.amp`) to speed up training on 4 GB VRAM.
3. **Intensity Clipping Before Normalization** — Test robust foreground clipping (e.g., 0.5–99.5th or 1–99th percentile) before z-score normalization to suppress bright vascular/artifact outliers.
4. **Preserve Left and Right Classes** — Use 3-class labels (`0=background`, `1=left`, `2=right`) to enable hemisphere-specific volumetric analysis and asymmetry indices.
5. **Two-Stage / ROI-Focused Segmentation** — Localize a bilateral medial temporal lobe ROI bounding box (or register to MNI ICBM152 template space) prior to fine hippocampus segmentation to drastically reduce the 1:1,617 imbalance.
6. **Rigorous Validation Protocol** — Implement 5-fold cross-validation across the 85 non-test subjects, early stopping, and save complete training/validation logs per epoch.
7. **Alternative Architectures & Post-Processing** — Benchmark 3D Attention U-Net, DynUNet/nnU-Net-style configurations, or UNETR (with adequate compute), plus morphological post-processing (keeping largest connected components per hemisphere).
8. **Expanded Evaluation Metrics** — Add HD95, Average Symmetric Surface Distance (ASSD), absolute/relative volume error (mm³), Bland–Altman agreement plots, and paired statistical tests.
9. **Modular Codebase & Deployment Prototype** — Populate `models/`, `training/metrics.py`, and `documentation/`, fix `.gitignore` formatting, add automated tests, and—only after achieving strong segmentation accuracy—develop the FastAPI inference service, MySQL storage, and Flutter client.

---

## References and Acknowledgements

### Datasets & Protocols

- **ADNI** — Alzheimer's Disease Neuroimaging Initiative. Data collection and sharing for this project used authorized ADNI resources ([https://adni.loni.usc.edu/](https://adni.loni.usc.edu/)).
- **EADC-ADNI HarP** — Boccardi, M., Bocchetta, M., Apostolova, L. G., et al. (2015). *Delphi definition of the EADC-ADNI Harmonized Protocol for hippocampal segmentation on magnetic resonance.* Alzheimer's & Dementia, 11(2), 126–138.
- **HarP Benchmark Labels** — Boccardi, M., Bocchetta, M., Morency, F. C., et al. (2015). *Training labels for hippocampal segmentation based on the EADC-ADNI harmonized hippocampal protocol.* Alzheimer's & Dementia, 11(2), 175–183.
- **ICBM152 Template** — Fonov, V., Evans, A. C., Botteron, K., et al. (2011). *Unbiased average age-appropriate atlases for pediatric studies.* NeuroImage, 54(1), 313–327 (MNI ICBM152 2009c nonlinear asymmetric template).

### Architectures & Loss Functions

- **3D U-Net** — Çiçek, Ö., Abdulkadir, A., Lienkamp, S. S., Brox, T., & Ronneberger, O. (2016). *3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation.* In MICCAI 2016, LNCS 9901, pp. 424–432.
- **U-Net** — Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* In MICCAI 2015, LNCS 9351, pp. 234–241.
- **Focal Loss** — Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection.* In ICCV 2017.

### Open-Source Frameworks

- **PyTorch** — Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* ([https://pytorch.org/](https://pytorch.org/))
- **MONAI** — Cardoso, M. J., et al. (2022). *MONAI: An open-source framework for deep learning in healthcare.* ([https://monai.io/](https://monai.io/))
- **SimpleITK**, **NiBabel**, **pydicom**, **NumPy**, **Pandas**, and **Matplotlib** open-source communities.

The team gratefully acknowledges the ADNI investigators, participating institutions, patients, and funding bodies, as well as the EADC-ADNI HarP working group for making standardized hippocampus segmentation benchmarks available to researchers.

---

## Disclaimer

This repository is an **academic and educational research prototype**. It is **not** intended to diagnose, treat, cure, or prevent Alzheimer's disease or any other medical condition. Segmentation outputs produced by this code—particularly given current baseline Dice scores (~0.14)—have **no clinical validity** and must never be used for patient care, clinical decision-making, or medical advice. Qualified healthcare professionals must handle all medical evaluations.

---

<a id="repository-hygiene-notes"></a>
<sub>**Repository Maintenance Note:** For contributors — (1) `training/train_unet_v4.py` is currently untracked in Git; (2) `.gitignore` contains stray PowerShell wrapper text (`@"` / `"@ | Set-Content`) on lines 1 and 46 that should be cleaned up manually; (3) `requirements.txt` is missing `monai`, `pydicom`, and `openpyxl` compared to `requirements_gpu.txt`; and (4) `idaSearch_10_16_2026 (1).xlsx` is tracked in Git and should be reviewed against ADNI data-use terms before keeping it in a public repository.</sub>
