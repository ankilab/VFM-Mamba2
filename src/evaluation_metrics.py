"""
Shared segmentation metrics for the VFSS bolus task.

All metrics operate on integer label volumes of shape (T, H, W) where T is the temporal axis (video frames) and
(H, W) are the spatial dimensions. The bolus task is binary (background=0, bolus=1), but the code is kept general,
such that it would also work for num_classes > 2.

The metrics are computed in different meaningful ways:

  - Overlap metrics (3D Dice, Precision, Recall): computed VOLUMETRICALLY over the whole video (all T*H*W voxels at once).
    This matches nnU-Net's 3d_fullres evaluation scheme.
  - Boundary metrics (HD95, NSD) and connected components: computed PER FRAME in 2D and then averaged over
    frames. The z-axis here is time, not a spatial dimension, so a true 3D surface distance would mix temporal
    frame-distance with spatial pixel-distance (one frame apart would be treated like one pixel apart).

Boundary-metric frame selection: frames in which both masks are empty are excluded because no boundary exists.
If exactly one mask contains foreground, the frame receives the worst possible boundary scores (NSD=0 and HD95
equal to the image diagonal). This prevents missed or hallucinated bolus occurrences from disappearing from the
boundary averages. ``num_boundary_frames`` reports the number of contributing (frame, foreground-class) pairs.
"""

import numpy as np
import torch
from scipy import ndimage
from monai.networks.utils import one_hot
from monai.metrics import compute_hausdorff_distance, compute_surface_dice, get_confusion_matrix, compute_confusion_matrix_metric

# Distance tolerance (in pixels) for the Normalized Surface Dice.
# A boundary pixel counts as "matched" if a boundary pixel of the other mask lies within this
# distance. In this case a 2 pixel tolerance is chosen (images are 256x256).
NSD_TOLERANCE = 2.0

# Column order used for the per-video CSV files (both inference.py and the baseline evaluation script rely on this
# so the outputs are directly comparable). inference.py additionally appends an "inference_time_s" column.
PER_VIDEO_METRIC_KEYS = [
    "3d_dice",
    "precision",
    "recall",
    "hd95",
    "nsd",
    "num_boundary_frames",
    "mean_abs_component_count_error",
]


def _foreground_dice(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int) -> float:
    """
    Computes the hard foreground Dice score between predicted and ground-truth label volumes.

    This metric computes a single global dice score over the entire video volume (all T*H*W voxels), instead of
    averaging individual per-frame dice scores. Therefore, this ensures strict comparability with the nnU-Net
    3d_fullres evaluation scheme.

    The dice score is computed per foreground class (label >= 1) over the whole video volume and is then averaged across
    the foreground classes (for the binary bolus task with num_classes=2 this is simply the bolus Dice). If a
    foreground class is absent in both prediction and ground truth, its Dice is defined as 1.0.

    Args:
        pred_volume: Predicted class labels of shape (T, H, W).
        gt_volume: Ground-truth class labels of shape (T, H, W).
        num_classes: Total number of classes including background.

    Returns:
        Mean foreground 3D Dice score in [0, 1].
    """
    dice_per_class = []
    for class_idx in range(1, num_classes):  # background (class=0) is always omitted to strictly compute foreground dice
        # Retrieve binary masks for the current class
        pred_cls = (pred_volume == class_idx)
        gt_cls = (gt_volume == class_idx)

        # 3D Dice: sum over the whole volume (T*H*W), not per frame, to match nnU-Net's volumetric evaluation.
        # Denominator is the union of A (prediction) and B (ground truth)
        denominator = pred_cls.sum() + gt_cls.sum()
        if denominator == 0:
            dice_per_class.append(1.0)  # class absent in both -> perfect agreement
        else:
            # Numerator is the intersection between A and B, therefore the logical AND is used
            intersection = (pred_cls & gt_cls).sum()
            dice_per_class.append(2.0 * intersection / denominator)  # Dice coefficient formula

    # If multiple foreground classes exists (num_classes > 2), the mean dice score over these classes is returned
    return float(np.mean(dice_per_class)) if dice_per_class else 0.0


def _foreground_precision_recall(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int) -> tuple[float, float]:
    """
    Computes volumetric foreground precision and recall (sensitivity) via MONAI, averaged over foreground classes.

    To stay consistent with the volumetric Dice, the metrics are calculated globally rather than per-frame.
    If a class is absent in only one mask, the corresponding undefined metric is set to 0.
    If it is absent in both masks, precision and recall are defined as 1.

    Args:
        pred_volume: Predicted class labels of shape (T, H, W).
        gt_volume: Ground-truth class labels of shape (T, H, W).
        num_classes: Total number of classes including background.

    Returns:
        Tuple (mean_precision, mean_recall), each in [0, 1] (or NaN if undefined for every foreground class).
    """
    if num_classes < 2:
        return float("nan"), float("nan")

    # One-hot volumes of shape (1, num_classes, T, H, W) for MONAI's confusion-matrix metric
    pred_one_hot = one_hot(torch.as_tensor(pred_volume, dtype=torch.long)[None, None], num_classes=num_classes, dim=1)
    gt_one_hot = one_hot(torch.as_tensor(gt_volume, dtype=torch.long)[None, None], num_classes=num_classes, dim=1)

    confusion = get_confusion_matrix(pred_one_hot, gt_one_hot, include_background=False)  # (1, num_foreground, 4)
    precision = compute_confusion_matrix_metric("precision", confusion)  # (1, num_foreground)
    recall = compute_confusion_matrix_metric("sensitivity", confusion)  # (1, num_foreground)

    # ---- MONAI returns NaN for precision when no foreground was predicted
    # (TP + FP = 0) and for recall when no foreground is present in the
    # ground truth (TP + FN = 0). Handle these cases explicitly so that
    # one-sided empty masks are not silently omitted during aggregation.
    # True if the class is absent from both prediction and ground truth.
    both_absent = torch.as_tensor(
        [[not np.any(pred_volume == c) and not np.any(gt_volume == c) for c in range(1, num_classes)]],
        dtype=torch.bool,
        device=precision.device,
    )
    # Converts boolean to float: 1.0 if both are empty, 0.0 if one side is missing
    undefined_value = both_absent.to(dtype=precision.dtype)  # 1 if both are empty, otherwise the worst value 0
    # If no foreground was predicted, assign 1.0 when both masks are empty
    # and 0.0 when foreground is present only in the ground truth.
    precision = torch.where(torch.isnan(precision), undefined_value, precision)
    # If no foreground is present in the ground truth, assign 1.0 when both
    # masks are empty and 0.0 when foreground is present only in the prediction.
    recall = torch.where(torch.isnan(recall), undefined_value, recall)
    # ----

    # Calculate mean precision and recall across the foreground classes (only relevant for more than one foreground class)
    # This could be expanded for multi class segmentations to log instead every class precision and recall separately
    mean_precision = torch.mean(precision).item()
    mean_recall = torch.mean(recall).item()
    return mean_precision, mean_recall


def _mean_boundary_metrics_over_valid_frames(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int,
                                             nsd_tolerance: float) -> tuple[float, float, int]:
    """
    Computes 2D Hausdorff distance HD95 and Normalized Surface Distance/Dice (NSD) per frame
    and averages them across valid frames.

    Distances are calculated strictly in pixels. A (frame, class) pair is excluded only if the class is absent in
    both prediction and ground truth. If the class is present in exactly one mask, NSD is set to 0 and HD95 to the
    image diagonal. If both masks contain the class, both metrics are calculated normally with MONAI.

    Args:
        pred_volume: Predicted class labels of shape (T, H, W).
        gt_volume: Ground-truth class labels of shape (T, H, W).
        num_classes: Total number of classes including background.
        nsd_tolerance: Distance tolerance (in pixels) for the Normalized Surface Dice.

    Returns:
        Tuple (mean_hd95, mean_nsd, num_boundary_frames). The metrics are NaN only if every (frame, class) pair is
        empty in both masks; num_boundary_frames counts the pairs that contributed.
    """
    num_foreground = num_classes - 1
    if num_foreground < 1:
        return float("nan"), float("nan"), 0


    _, height, width = pred_volume.shape
    # Maximum Euclidean distance between discrete pixel centers (from (0, 0) to (H-1, W-1))
    image_diagonal = float(np.hypot(height - 1, width - 1))
    hd95_values = []
    nsd_values = []

    for class_idx in range(1, num_classes):
        pred_cls = pred_volume == class_idx
        gt_cls = gt_volume == class_idx
        pred_present = pred_cls.reshape(pred_volume.shape[0], -1).any(axis=1)
        gt_present = gt_cls.reshape(gt_volume.shape[0], -1).any(axis=1)

        exactly_one_present = pred_present ^ gt_present  # XOR
        num_one_present = int(exactly_one_present.sum())
        hd95_values.extend([image_diagonal] * num_one_present)
        nsd_values.extend([0.0] * num_one_present)

        # Calculate the actual surface metrics in one batch for all frames where both masks contain this class.
        both_present_idx = np.flatnonzero(pred_present & gt_present)
        if both_present_idx.size > 0:
            pred_one_hot = one_hot(
                torch.as_tensor(pred_volume[both_present_idx], dtype=torch.long).unsqueeze(1),
                num_classes=num_classes, dim=1)
            gt_one_hot = one_hot(
                torch.as_tensor(gt_volume[both_present_idx], dtype=torch.long).unsqueeze(1),
                num_classes=num_classes, dim=1)

            hd95_all_classes = compute_hausdorff_distance(pred_one_hot, gt_one_hot, include_background=False, percentile=95).cpu().numpy()
            nsd_all_classes = compute_surface_dice(pred_one_hot, gt_one_hot,
                class_thresholds=[float(nsd_tolerance)] * num_foreground, include_background=False).cpu().numpy()

            hd95 = hd95_all_classes[:, class_idx - 1]
            nsd = nsd_all_classes[:, class_idx - 1]

            if not np.all(np.isfinite(hd95)) or not np.all(np.isfinite(nsd)):
                raise RuntimeError("MONAI returned a non-finite (NaN, inf) boundary metric although both masks were non-empty.")

            hd95_values.extend(hd95.tolist())
            nsd_values.extend(nsd.tolist())

    num_boundary_frames = len(hd95_values)
    if num_boundary_frames == 0:
        return float("nan"), float("nan"), 0

    return float(np.mean(hd95_values)), float(np.mean(nsd_values)), num_boundary_frames


def _mean_absolute_component_count_error(pred_volume: np.ndarray, gt_volume: np.ndarray,
                                         num_classes: int) -> float:
    """
    Computes the mean absolute difference in connected-component counts per frame and foreground class.

    Connectivity is 8-connected in 2D. All frames are included, and an empty mask has zero components. Consequently,
    both additional predicted components and missing predicted components increase the error. For the binary bolus
    task, this is the mean absolute component-count difference across all frames of the video.

    Args:
        pred_volume: Predicted class labels of shape (T, H, W).
        gt_volume: Ground-truth class labels of shape (T, H, W).
        num_classes: Total number of classes including background.

    Returns:
        Mean absolute component-count error. Zero denotes perfect count agreement; lower values are better.
    """
    structure = ndimage.generate_binary_structure(2, 2)  # 8-connectivity in 2D
    absolute_errors = []

    for class_idx in range(1, num_classes):
        for pred_frame, gt_frame in zip(pred_volume, gt_volume):
            _, pred_num_components = ndimage.label(pred_frame == class_idx, structure=structure)
            _, gt_num_components = ndimage.label(gt_frame == class_idx, structure=structure)
            absolute_errors.append(abs(pred_num_components - gt_num_components))

    return float(np.mean(absolute_errors)) if absolute_errors else float("nan")


def compute_video_metrics(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int,
                          nsd_tolerance: float = NSD_TOLERANCE) -> dict[str, float]:
    """
    Computes the full metric suite for one video (prediction vs. ground truth).

    See the module docstring for the treatment of the temporal axis: Dice/Precision/Recall are volumetric,
    HD95/NSD and the number of connected components are calculated per-frame and averaged over the frames.

    Notes:
        - Detection Failure (Dice/Recall): Volumetric metrics penalize complete misses (model predicts
          background only) with a strict score of 0.0, dragging down the average.
        - Boundary quality metrics (HD95, NSD): Frames with foreground in exactly one mask receive the worst possible
          score. Frames in which both masks are empty are excluded because no boundary exists.

    Args:
        pred_volume: Predicted class labels of shape (T, H, W).
        gt_volume: Ground-truth class labels of shape (T, H, W).
        num_classes: Total number of classes including background.
        nsd_tolerance: Distance tolerance (in pixels) for the Normalized Surface Dice.

    Returns:
        Dict with keys matching PER_VIDEO_METRIC_KEYS.
    """
    if pred_volume.shape != gt_volume.shape:
        raise ValueError(f"Prediction shape {pred_volume.shape} does not match ground-truth shape {gt_volume.shape}.")


    dice_3d = _foreground_dice(pred_volume, gt_volume, num_classes)
    precision, recall = _foreground_precision_recall(pred_volume, gt_volume, num_classes)

    # Boundary metrics include frames with foreground in either mask; only frames where both masks are empty are skipped.
    hd95, nsd, num_boundary_frames = _mean_boundary_metrics_over_valid_frames(pred_volume, gt_volume, num_classes, nsd_tolerance)

    component_count_error = _mean_absolute_component_count_error(pred_volume, gt_volume, num_classes)


    # Changes in this return dict need to be changed in PER_VIDEO_METRIC_KEYS as well
    return {
        "3d_dice": dice_3d,
        "precision": precision,
        "recall": recall,
        "hd95": hd95,
        "nsd": nsd,
        "num_boundary_frames": float(num_boundary_frames),
        "mean_abs_component_count_error": component_count_error,
    }


def aggregate_metrics(per_video_metrics: list[dict[str, float]]) -> dict[str, float]:
    """
    Aggregates a list of per-video metric dicts into a single mean dict (NaN-aware).

    NaN values (e.g. boundary metrics for a video without any both-present frame) are ignored per key, so a single
    undefined video does not wipe out the mean. Keys that are NaN for every video stay NaN.

    Args:
        per_video_metrics: List of metric dicts as returned by compute_video_metrics (may include extra keys such as
            an inference time, which are aggregated too).

    Returns:
        Dict mapping every metric key to its NaN-aware mean over the videos (empty dict if the input is empty).
    """
    if not per_video_metrics:
        return {}

    keys = per_video_metrics[0].keys()
    aggregated = {}
    for key in keys:
        values = np.array([m[key] for m in per_video_metrics], dtype=np.float64)
        if np.all(np.isnan(values)):
            aggregated[key] = float("nan")
        else:
            aggregated[key] = float(np.nanmean(values))
    return aggregated

