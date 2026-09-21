"""Recalculate validation metrics for the nnU-Net and U-Mamba2 baselines.

For every baseline configuration, the script evaluates the out-of-fold
predictions from folds 0--4 and writes:

    metrics_per_video_v2.csv
    metrics_per_patient_v2.csv
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent.parent  # Resolves up to 'Master Thesis Code'
SRC_DIR = PROJECT_ROOT / "src"
DATASET_OVERVIEW_PATH = (PROJECT_ROOT / "Datasets" / "corrected_dataset_raw_256x256" / "dataset_split_overview.csv")
sys.path.insert(0, str(SRC_DIR))

from evaluation_metrics import NSD_TOLERANCE, PER_VIDEO_METRIC_KEYS, compute_video_metrics


NUM_CLASSES = 2


def load_video_to_patient() -> dict[str, str]:
    """Read the patient ID belonging to each video from the dataset overview."""
    table = pd.read_csv(
        DATASET_OVERVIEW_PATH,
        usecols=["video_name", "patient_id"],
        dtype=str,
    ).drop_duplicates()

    if table["video_name"].duplicated().any():
        raise ValueError("At least one video is assigned to multiple patient IDs.")

    return dict(zip(table["video_name"], table["patient_id"]))


def load_volume(path: Path) -> np.ndarray:
    """Load an integer label volume with temporal shape (T, H, W)."""
    volume = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume at {path}, found {volume.shape}")
    return volume.astype(np.int64)


def evaluate_cross_validation(
    config_dir: Path,
    gt_folder: Path,
    video_to_patient: dict[str, str],
) -> None:
    """Evaluate all available out-of-fold predictions of one configuration."""
    rows: list[dict[str, object]] = []

    for fold in range(5):
        val_folder = config_dir / f"fold_{fold}" / "validation"
        if not val_folder.is_dir():
            continue

        prediction_files = sorted(val_folder.glob("*.nii.gz"))
        if not prediction_files:
            print(f"  -> Warning: No .nii.gz files found in fold {fold}. Skipping.")
            continue

        for pred_path in prediction_files:
            gt_path = gt_folder / pred_path.name
            if not gt_path.is_file():
                raise FileNotFoundError(f"Ground truth not found: {gt_path}")

            prediction = load_volume(pred_path)
            ground_truth = load_volume(gt_path)
            if prediction.shape != ground_truth.shape:
                raise ValueError(
                    f"Shape mismatch for {pred_path.name}: prediction "
                    f"{prediction.shape}, ground truth {ground_truth.shape}"
                )

            video_name = pred_path.name.removesuffix(".nii.gz").removeprefix("video_").replace("-", "_") + ".mp4"
            if video_name not in video_to_patient:
                raise KeyError(f"Patient ID missing for video: {video_name}")

            metrics = compute_video_metrics(
                prediction,
                ground_truth,
                NUM_CLASSES,
                nsd_tolerance=NSD_TOLERANCE,
            )
            rows.append(
                {
                    "video_name": video_name,
                    "fold": fold,
                    **metrics,
                }
            )

    if not rows:
        print(f"  -> No videos were evaluated for {config_dir.name}.")
        return

    per_video = pd.DataFrame(
        rows,
        columns=["video_name", "fold", *PER_VIDEO_METRIC_KEYS],
    ).sort_values(["fold", "video_name"])

    duplicate_videos = per_video.loc[
        per_video["video_name"].duplicated(), "video_name"
    ].tolist()
    if duplicate_videos:
        raise ValueError(
            "Videos occurred in more than one validation fold: "
            f"{duplicate_videos}"
        )

    per_video.to_csv(config_dir / "metrics_per_video_v2.csv", index=False)

    per_video["patient_id"] = per_video["video_name"].map(video_to_patient)
    aggregations = {
        metric: "sum" if metric == "num_boundary_frames" else "mean"
        for metric in PER_VIDEO_METRIC_KEYS
    }
    per_patient = (
        per_video.groupby("patient_id", as_index=False)
        .agg({"video_name": "count", **aggregations})
        .rename(columns={"video_name": "num_recordings"})
    )
    per_patient["num_boundary_frames"] = per_patient[
        "num_boundary_frames"
    ].astype(int)
    per_patient.to_csv(config_dir / "metrics_per_patient_v2.csv", index=False)

    print(
        f"  -> Evaluated {len(per_video)} videos from "
        f"{len(per_patient)} patients."
    )


def main() -> None:
    print("Starting baseline metric recalculation.\n")

    gt_folder = (
        PROJECT_ROOT
        / "Baseline models"
        / "temporal models"
        / "nnUNet3d"
        / "nnUNet_preprocessed"
        / "Dataset105_Bolus3D_256x256"
        / "gt_segmentations"
    )
    if not gt_folder.is_dir():
        raise FileNotFoundError(f"Ground-truth folder not found: {gt_folder}")

    if not DATASET_OVERVIEW_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset overview not found: {DATASET_OVERVIEW_PATH}"
        )
    video_to_patient = load_video_to_patient()

    baselines = {
        "U-Mamba2": PROJECT_ROOT / "Baseline models" / "temporal models" / "U-Mamba2" / "nnUNet_results" / "Dataset105_Bolus3D_256x256",
        "nnUNet3d": PROJECT_ROOT / "Baseline models" / "temporal models" / "nnUNet3d" / "nnUNet_results" / "Dataset105_Bolus3D_256x256"
    }

    for model_name, base_dir in baselines.items():
        print(f"Evaluating {model_name}")
        if not base_dir.is_dir():
            print(f"Directory not found: {base_dir}. Skipping {model_name}.\n")
            continue

        config_dirs = sorted(
            directory
            for directory in base_dir.iterdir()
            if directory.is_dir() and "nnUNetTrainer_VFSS" in directory.name
        )
        if not config_dirs:
            print(f"No configuration folders found in {base_dir}\n")
            continue

        for config_dir in config_dirs:
            print(f"Processing configuration: {config_dir.name}")
            evaluate_cross_validation(
                config_dir,
                gt_folder,
                video_to_patient,
            )
        print()

    print("All baseline evaluations finished successfully.")


if __name__ == "__main__":
    main()
