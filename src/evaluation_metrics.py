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

Boundary-metric frame selection: HD95 / NSD require a surface in BOTH masks, so they are only defined on
frames where prediction AND ground truth both contain foreground. Frames where only one (or neither) contains
foreground are excluded from the boundary averages; those errors are captured by volumetric metrics (Dice, Recall).
The number of contributing frames is reported as ``num_boundary_frames`` for transparency. If no frame qualifies
(e.g. a video with no bolus at all, or a total miss), the boundary metrics are NaN for that video and are ignored
by the NaN-aware aggregation.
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
    "pred_mean_components_per_frame",
    "pred_std_components_per_frame",
    "gt_mean_components_per_frame",
    "gt_std_components_per_frame",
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
# The following code calculates exactly the same Dice values (tested on config03-1/nf8/fold0, so I could
# use MONAI as well, but I already have my custom implementation that is surely correct now, since the values match.
# def _foreground_dice(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int) -> float:
#     """
#     Computes the hard foreground Dice score using MONAI over the 3D video volume.
#     """
#     pred_tensor = torch.from_numpy(pred_volume).unsqueeze(0).unsqueeze(0)
#     gt_tensor = torch.from_numpy(gt_volume).unsqueeze(0).unsqueeze(0)
#
#     pred_onehot = one_hot(pred_tensor, num_classes=num_classes)
#     gt_onehot = one_hot(gt_tensor.long(), num_classes=num_classes)
#
#     metric = DiceMetric(include_background=False, reduction="mean", ignore_empty=False)
#     metric(y_pred=pred_onehot, y=gt_onehot)
#
#     dice_score = metric.aggregate().item()
#
#     if np.isnan(dice_score):
#         return 1.0
#
#     return float(dice_score)


def _foreground_precision_recall(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int) -> tuple[float, float]:
    """
    Computes volumetric foreground precision and recall (sensitivity) via MONAI, averaged over foreground classes.

    To stay consistent with the volumetric Dice, the metrics are calculated globally rather than per-frame.
    Undefined ratios (e.g., precision when the model predicts no foreground at all) evaluate to NaN.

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

    # Calculate mean precision and recall across the foreground classes (only relevant for more than one foreground class)
    # This could be expanded for multi class segmentations to log instead every class precision and recall separately
    mean_precision = torch.nanmean(precision).item()
    mean_recall = torch.nanmean(recall).item()
    return mean_precision, mean_recall


def _mean_boundary_metrics_over_valid_frames(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int,
                                             nsd_tolerance: float) -> tuple[float, float, int]:
    """
    Computes 2D Hausdorff distance HD95 and Normalized Surface Distance/Dice (NSD) per frame
    and averages them across valid frames.

    Distances are calculated strictly in pixels. Only (frame, class) pairs where the
    class is present in both prediction and ground truth are used to calculate the mean.
    This prevents mixing up detection errors with boundary errors. Otherwise, complete misses would
    inject 0.0s or infs and obscure whether the model actually drew bad contours or just missed the object.
    (Misses are covered by the dice score, therefore this function is only to check the boundary quality.)

    Args:
        pred_volume: Predicted class labels of shape (T, H, W).
        gt_volume: Ground-truth class labels of shape (T, H, W).
        num_classes: Total number of classes including background.
        nsd_tolerance: Distance tolerance (in pixels) for the Normalized Surface Dice.

    Returns:
        Tuple (mean_hd95, mean_nsd, num_boundary_frames). The metrics are NaN if no frame qualifies;
        num_boundary_frames counts the (frame, class) pairs that contributed.
    """
    num_foreground = num_classes - 1
    if num_foreground < 1:
        return float("nan"), float("nan"), 0


    # Check for every frame_idx if the prediction and the ground truth mask contain foreground values. Only if
    # foreground values are present in both, then the boundary metrics are evaluated.
    num_frames = pred_volume.shape[0]
    pred_has_fg = (pred_volume >= 1).reshape(num_frames, -1).any(axis=1)  # Returns an array of length num_frames, which indicates for every frame whether it has foreground or not
    gt_has_fg = (gt_volume >= 1).reshape(num_frames, -1).any(axis=1)
    frame_idx = np.nonzero(pred_has_fg & gt_has_fg)[0]  # Returns an array containing only the frame indices which have foreground in both pred and gt
    if frame_idx.size == 0:
        return float("nan"), float("nan"), 0

    # Select only the important frame indices for the later calculation
    pred_sel = pred_volume[frame_idx]  # (B, H, W)
    gt_sel = gt_volume[frame_idx]

    # Builds a 2d boolean matrix (num_selected_frames, num_foreground) that checks for every frame and every class
    # individually, if the current class is present in both the prediction AND the ground truth (because only then boundary metric can be computed)
    both_present = np.stack(
        [((pred_sel == c).reshape(frame_idx.size, -1).any(axis=1) & (gt_sel == c).reshape(frame_idx.size, -1).any(axis=1))
         for c in range(1, num_classes)], axis=1)  # (num_selected_frames, num_foreground)
    if not both_present.any():
        return float("nan"), float("nan"), 0

    # One-hot encode as (B, num_classes, H, W) for MONAI (batch = selected frames)
    pred_one_hot = one_hot(torch.as_tensor(pred_sel, dtype=torch.long).unsqueeze(1), num_classes=num_classes, dim=1)
    gt_one_hot = one_hot(torch.as_tensor(gt_sel, dtype=torch.long).unsqueeze(1), num_classes=num_classes, dim=1)

    class_thresholds = [float(nsd_tolerance)] * num_foreground

    hd95 = compute_hausdorff_distance(pred_one_hot, gt_one_hot, include_background=False, percentile=95)
    nsd = compute_surface_dice(pred_one_hot, gt_one_hot, class_thresholds=class_thresholds, include_background=False)

    hd95_np = hd95.cpu().numpy()
    nsd_np = nsd.cpu().numpy()

    # Only choose values for the mean calculation which are True in the both_present boolean mask
    mean_hd95 = float(np.nanmean(hd95_np[both_present]))
    mean_nsd = float(np.nanmean(nsd_np[both_present]))

    # Total number of valid (frame, class) pairs that contributed to the average.
    # The closer this number is to the (actual number of ground truth frames with objects) * (number of foreground classes),
    # the more meaningful the boundary metrics are and the better the prediction (less missing data).
    num_boundary_frames = int(both_present.sum())
    return mean_hd95, mean_nsd, num_boundary_frames


def _connected_components_per_frame(volume: np.ndarray, num_classes: int) -> tuple[float, float]:
    """
    Computes the mean and standard deviation of connected components per frame over valid frames, evaluated per foreground class.

    Connectivity is 8-connected in 2D (diagonally touching pixels form a single component).
    Each class is evaluated individually, i.e. if a frame contains multiple foreground classes, their components
    are counted separately. Frames where a specific class is absent are ignored for that class, so they do not pull
    the average toward zero.

    Args:
        volume: Integer label volume of shape (T, H, W).
        num_classes: Total number of classes including background.

    Returns:
        Tuple (mean_components, std_components) across all valid (frame, class) pairs
        (NaN, NaN if no foreground is present anywhere).
    """
    structure = ndimage.generate_binary_structure(2, 2)  # 8-connectivity in 2D, so it just generates a 3x3 2d array with only True values
    counts = []

    # Iterate over each foreground class (skipping background 0)
    for class_idx in range(1, num_classes):
        for frame in volume:
            class_mask = frame == class_idx
            # Skip if the current class is completely absent in this frame
            if not class_mask.any():
                continue

            _, num_components = ndimage.label(class_mask, structure=structure)
            counts.append(num_components)

    if not counts:
        return float("nan"), float("nan")

    return float(np.mean(counts)), float(np.std(counts))


def compute_video_metrics(pred_volume: np.ndarray, gt_volume: np.ndarray, num_classes: int,
                          nsd_tolerance: float = NSD_TOLERANCE) -> dict[str, float]:
    """
    Computes the full metric suite for one video (prediction vs. ground truth).

    See the module docstring for the treatment of the temporal axis: Dice/Precision/Recall are volumetric,
    HD95/NSD and the number of connected components are calculated per-frame and averaged over the frames, and the
    2D Dice metrics measure spatial performance and temporal frame-to-frame volatility.

    Notes:
        - Detection Failure (Dice/Recall): Volumetric metrics penalize complete misses (model predicts
          background only) with a strict score of 0.0, dragging down the average.
        - Boundary quality metrics (HD95, NSD): Boundary metrics isolate how well the edge is drawn *when* a
          bolus is found. Therefore, they skip frames where the bolus is completely missed or hallucinated.
          This ensures detection errors aren't wrongly mixed into contour evaluations.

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

    # num_boundary_frames is the number of frames that contained a boundary, i.e. contained a foreground in the
    # prediction and the ground truth. These are the only frames which are used to calculate HD95 and the Normalized Surface Dice.
    hd95, nsd, num_boundary_frames = _mean_boundary_metrics_over_valid_frames(pred_volume, gt_volume, num_classes, nsd_tolerance)

    pred_mean_comp, pred_std_comp = _connected_components_per_frame(pred_volume, num_classes)
    gt_mean_comp, gt_std_comp = _connected_components_per_frame(gt_volume, num_classes)


    # Changes in this return dict need to be changed in PER_VIDEO_METRIC_KEYS as well
    return {
        "3d_dice": dice_3d,
        "precision": precision,
        "recall": recall,
        "hd95": hd95,
        "nsd": nsd,
        "num_boundary_frames": float(num_boundary_frames),
        "pred_mean_components_per_frame": pred_mean_comp,
        "pred_std_components_per_frame": pred_std_comp,
        "gt_mean_components_per_frame": gt_mean_comp,
        "gt_std_components_per_frame": gt_std_comp,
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


if __name__ == "__main__":
    # Just for testing reasons
    print("Testing _components_per_frame_stats")

    # 2D Frame (8-Connectivity)
    frame_2d_1 = np.array([[
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1]
    ]], dtype=np.uint8)
    res_mean_1, res_std_1 = _connected_components_per_frame(frame_2d_1, num_classes=2)
    print(f"2D Frame 8-Connectivity: mean={res_mean_1}, std={res_std_1} (Expected mean: 2.0)")

    # 2D Frame (Multi-class separation)
    frame_2d_2 = np.array([[
        [1, 1, 2, 2, 2],
        [1, 1, 0, 2, 2],
        [0, 0, 0, 0, 0],
        [3, 0, 0, 0, 3]
    ]], dtype=np.uint8)
    res_mean_2, res_std_2 = _connected_components_per_frame(frame_2d_2, num_classes=4)
    print(f"2D Frame multi-class: mean={res_mean_2:.3f}, std={res_std_2:.3f} (Expected mean: 1.333)")

    # 3D Volume (Skipping logic)
    volume_3d = np.zeros((3, 5, 5), dtype=np.uint8)
    volume_3d[0, 0, 0] = 1
    volume_3d[0, 4, 4] = 1
    volume_3d[0, 0, 4] = 2
    volume_3d[2, 2, 2] = 2
    volume_3d[2, 4, 0] = 2
    res_mean_3, res_std_3 = _connected_components_per_frame(volume_3d, num_classes=3)
    print(f"3D Volume skipping logic: mean={res_mean_3:.3f}, std={res_std_3:.3f} (Expected mean: 1.667)")

    # Empty 3D Volume
    volume_empty = np.zeros((4, 10, 10), dtype=np.uint8)
    res_mean_4, res_std_4 = _connected_components_per_frame(volume_empty, num_classes=3)
    print(f"Empty 3D Volume: mean={res_mean_4}, std={res_std_4} (Expected: nan, nan)")

    print("\nTesting _foreground_dice (3D)")

    pred_dice = np.zeros((2, 5, 5), dtype=np.uint8)
    gt_dice = np.zeros((2, 5, 5), dtype=np.uint8)
    pred_dice[0, 0:2, 0:2] = 1
    gt_dice[0, 0:2, 0:2] = 1

    # Perfect match
    res_dice_perfect = _foreground_dice(pred_dice, gt_dice, num_classes=2)
    print(f"Perfect match: {res_dice_perfect} (Expected: 1.0)")

    # Partial match (Pred has 5 pixels, GT has 4, intersection is 4)
    pred_dice[1, 0, 0] = 1
    res_dice_partial = _foreground_dice(pred_dice, gt_dice, num_classes=2)
    print(f"Partial match: {res_dice_partial:.3f} (Expected: 0.889)")

    # Empty volumes
    res_dice_empty = _foreground_dice(volume_empty, volume_empty, num_classes=2)
    print(f"Empty volumes: {res_dice_empty} (Expected: 1.0)")

    print("\nTesting _foreground_precision_recall")

    # Reuse pred_dice and gt_dice from partial match
    p, r = _foreground_precision_recall(pred_dice, gt_dice, num_classes=2)
    print(f"Partial PR: Precision={p:.1f}, Recall={r:.1f} (Expected: P=0.8, R=1.0)")

    print("\nTesting _mean_boundary_metrics_over_valid_frames")

    pred_bound = np.zeros((1, 10, 10), dtype=np.uint8)
    gt_bound = np.zeros((1, 10, 10), dtype=np.uint8)
    pred_bound[0, 5, 5] = 1
    gt_bound[0, 5, 5] = 1

    hd95, nsd, num_bound = _mean_boundary_metrics_over_valid_frames(pred_bound, gt_bound, num_classes=2, nsd_tolerance=2.0)
    print(f"Exact boundary match: hd95={hd95:.1f}, nsd={nsd:.1f}, valid_frames={num_bound} (Expected: hd95=0.0, nsd=1.0, frames=1)")

    print("\nTesting aggregate_metrics")

    metrics_list = [
        {"3d_dice": 0.8, "hd95": 1.0, "nsd": float("nan")},
        {"3d_dice": 0.9, "hd95": 2.0, "nsd": float("nan")},
        {"3d_dice": 1.0, "hd95": float("nan"), "nsd": float("nan")}
    ]
    agg = aggregate_metrics(metrics_list)
    print(f"Aggregated 3D dice: {agg['3d_dice']:.2f} (Expected: 0.90)")
    print(f"Aggregated hd95: {agg['hd95']:.2f} (Expected: 1.50)")
    print(f"Aggregated nsd: {agg['nsd']} (Expected: nan)")