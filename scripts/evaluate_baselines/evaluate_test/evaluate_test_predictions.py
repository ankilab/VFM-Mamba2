"""Recalculate metrics for the selected nnU-Net and U-Mamba2 models on the held-out test set.

For each model, the script writes ``metrics_per_video_v2.csv`` and ``metrics_per_patient_v2.csv`` into the
corresponding test-prediction folder.

- nnUNet3d: .../3d_fullres_b16_p04/test_predictions
- U-Mamba2: .../3d_fullres_b16_p08/test_predictions
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk


DATASET_NAME = "Dataset105_Bolus3D_256x256"
EXPECTED_TEST_CASES = 21
NUM_CLASSES = 2


def find_project_root(start: Path) -> Path:
    """Find the repository root independently of the script's exact location."""
    for candidate in (start, *start.parents):
        if (candidate / "src" / "evaluation_metrics.py").is_file() and (candidate / "Baseline models").is_dir():
            return candidate
    raise RuntimeError("Could not locate the project root. Place this script inside the Master Thesis Code repository.")


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = find_project_root(CURRENT_DIR)
SRC_DIR = PROJECT_ROOT / "src"
DATASET_OVERVIEW_PATH = PROJECT_ROOT / "Datasets" / "corrected_dataset_raw_256x256" / "dataset_split_overview.csv"
sys.path.insert(0, str(SRC_DIR))

from evaluation_metrics import NSD_TOLERANCE, PER_VIDEO_METRIC_KEYS, compute_video_metrics


def load_video_to_patient() -> dict[str, str]:
    """Read the patient ID belonging to each video from the dataset overview."""
    table = pd.read_csv(DATASET_OVERVIEW_PATH, usecols=["video_name", "patient_id"], dtype=str).drop_duplicates()
    if table["video_name"].duplicated().any():
        raise ValueError("At least one video is assigned to multiple patient IDs.")
    return dict(zip(table["video_name"], table["patient_id"]))


def load_label_volume(path: Path, num_classes: int) -> np.ndarray:
    """Load a NIfTI label map and reject non-integer or invalid labels."""
    volume = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume at {path}, found {volume.shape}")
    if not np.all(np.isfinite(volume)):
        raise ValueError(f"Non-finite values found in {path}")
    if not np.allclose(volume, np.rint(volume)):
        raise ValueError(f"Non-integer values found in label map {path}")

    volume = np.rint(volume).astype(np.int64)
    labels = set(np.unique(volume).tolist())
    valid_labels = set(range(num_classes))
    if not labels.issubset(valid_labels):
        raise ValueError(f"Unexpected labels {sorted(labels)} in {path}; expected a subset of {sorted(valid_labels)}.")
    return volume


def prediction_to_video_name(prediction_path: Path) -> str:
    """Convert an nnU-Net case filename to the video name used in the dataset overview."""
    case_name = prediction_path.name.removesuffix(".nii.gz").removeprefix("video_").replace("-", "_")
    return f"{case_name}.mp4"


def write_metric_csvs(prediction_folder: Path, rows: list[dict[str, object]], video_to_patient: dict[str, str]) -> None:
    """Write recording-level metrics and their patient-level aggregation."""
    per_video = pd.DataFrame(rows, columns=["video_name", *PER_VIDEO_METRIC_KEYS]).sort_values("video_name")
    missing_videos = sorted(set(per_video["video_name"]) - set(video_to_patient))
    if missing_videos:
        raise KeyError(f"Patient IDs are missing for videos: {missing_videos}")

    per_video.to_csv(prediction_folder / "metrics_per_video_v2.csv", index=False)
    per_video["patient_id"] = per_video["video_name"].map(video_to_patient)
    aggregations = {metric: "sum" if metric == "num_boundary_frames" else "mean" for metric in PER_VIDEO_METRIC_KEYS}
    per_patient = per_video.groupby("patient_id", as_index=False).agg({"video_name": "count", **aggregations}).rename(columns={"video_name": "num_recordings"})
    per_patient["num_boundary_frames"] = per_patient["num_boundary_frames"].astype(int)
    per_patient.to_csv(prediction_folder / "metrics_per_patient_v2.csv", index=False)


def evaluate_prediction_folder(model_name: str, prediction_folder: Path, gt_folder: Path, video_to_patient: dict[str, str], expected_cases: int, num_classes: int) -> set[str]:
    """Evaluate one selected model on every test case."""
    if not prediction_folder.is_dir():
        raise FileNotFoundError(f"Prediction folder for {model_name} not found: {prediction_folder}")

    prediction_files = sorted(prediction_folder.glob("*.nii.gz"))
    if len(prediction_files) != expected_cases:
        raise RuntimeError(f"{model_name}: expected {expected_cases} predictions, but found {len(prediction_files)} in {prediction_folder}.")

    missing_ground_truth = [prediction.name for prediction in prediction_files if not (gt_folder / prediction.name).is_file()]
    if missing_ground_truth:
        raise FileNotFoundError(f"{model_name}: ground truth is missing for {len(missing_ground_truth)} prediction(s): {', '.join(missing_ground_truth)}")

    rows: list[dict[str, object]] = []
    print(f"\nEvaluating {model_name} ({len(prediction_files)} test videos)")

    for index, prediction_path in enumerate(prediction_files, start=1):
        gt_path = gt_folder / prediction_path.name
        prediction = load_label_volume(prediction_path, num_classes)
        ground_truth = load_label_volume(gt_path, num_classes)
        if prediction.shape != ground_truth.shape:
            raise ValueError(f"Shape mismatch for {prediction_path.name}: prediction {prediction.shape}, ground truth {ground_truth.shape}.")

        video_name = prediction_to_video_name(prediction_path)
        metrics = compute_video_metrics(prediction, ground_truth, num_classes, nsd_tolerance=NSD_TOLERANCE)
        rows.append({"video_name": video_name, **metrics})
        print(f"  [{index:02d}/{len(prediction_files)}] {prediction_path.name}")

    write_metric_csvs(prediction_folder, rows, video_to_patient)
    print(f"Saved: {prediction_folder / 'metrics_per_video_v2.csv'}")
    print(f"Saved: {prediction_folder / 'metrics_per_patient_v2.csv'}")
    return {prediction.name for prediction in prediction_files}


def parse_args() -> argparse.Namespace:
    default_gt_folder = PROJECT_ROOT / "Baseline models" / "temporal models" / "nnUNet3d" / "nnUNet_raw" / DATASET_NAME / "labelsTs"
    parser = argparse.ArgumentParser(description="Evaluate selected nnU-Net and U-Mamba2 test predictions.")
    parser.add_argument("--gt-folder", type=Path, default=default_gt_folder, help=f"Folder containing test ground-truth NIfTI masks. Default: {default_gt_folder}")
    parser.add_argument("--expected-cases", type=int, default=EXPECTED_TEST_CASES, help=f"Expected number of test videos (default: {EXPECTED_TEST_CASES}).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gt_folder = args.gt_folder.expanduser().resolve()
    if not gt_folder.is_dir():
        raise FileNotFoundError(f"Test ground-truth folder not found: {gt_folder}\nPass the correct location with --gt-folder.")
    if len(list(gt_folder.glob("*.nii.gz"))) != args.expected_cases:
        raise RuntimeError(f"Expected {args.expected_cases} test ground-truth masks in {gt_folder}.")
    if not DATASET_OVERVIEW_PATH.is_file():
        raise FileNotFoundError(f"Dataset overview not found: {DATASET_OVERVIEW_PATH}")

    temporal_models_dir = PROJECT_ROOT / "Baseline models" / "temporal models"
    nnunet_results = temporal_models_dir / "nnUNet3d" / "nnUNet_results" / DATASET_NAME
    umamba_results = temporal_models_dir / "U-Mamba2" / "nnUNet_results" / DATASET_NAME
    configurations = [
        ("nnUNet3d_p04_5fold_ensemble", nnunet_results / "nnUNetTrainer_VFSS__nnUNetPlans__3d_fullres_b16_p04" / "test_predictions"),
        ("U-Mamba2_p08_5fold_ensemble", umamba_results / "nnUNetTrainer_VFSS__nnUNetPlans__3d_fullres_b16_p08" / "test_predictions"),
    ]

    video_to_patient = load_video_to_patient()
    reference_filenames: set[str] | None = None
    for model_name, prediction_folder in configurations:
        filenames = evaluate_prediction_folder(model_name, prediction_folder, gt_folder, video_to_patient, args.expected_cases, NUM_CLASSES)
        if reference_filenames is None:
            reference_filenames = filenames
        elif filenames != reference_filenames:
            missing = sorted(reference_filenames - filenames)
            additional = sorted(filenames - reference_filenames)
            raise RuntimeError(f"The two models were not evaluated on identical test cases. Missing: {missing}; additional: {additional}.")

    print("\nTest-set metric recalculation completed successfully.")


if __name__ == "__main__":
    main()
