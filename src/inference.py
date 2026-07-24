"""
Inference script for VFSS bolus segmentation.

Two modes:
    Validation: Runs inference on the validation fold(s) using cross-validation checkpoints.
            Results are written to src/checkpoints/<config>/fold<i>/inference/
    Test: Runs inference on the held-out test set using the final_training checkpoint.
            Results are written to src/checkpoints/<config>/final_training/inference/

For each video, predicted masks are saved as NIfTI volumes and several metrics (3D Dice, Precision, Recall, HD95,
NSD, connected components, mean 2D Dice, and frame-to-frame 2D Dice difference) are computed.

Two inference approaches are available (selected via --approach):
    - sliding_window: a stride-1 sliding window of config.training.num_frames frames (identical to training),
      with softmax probabilities averaged across overlapping clips.
    - full_video: the entire video is fed through the model in a single forward pass (no windowing), so the
      temporal model (Mamba) sees the complete sequence as one clip.
Validation runs both approaches by default (to compare and select on the cross-validation results). Test inference
requires committing to a single approach via --approach, so the test score cannot be cherry-picked.
Normalization is identical to training (rescale to [0, 1], depending on config.training.normalization).

Each inference folder contains one subfolder per executed approach:
    inference/sliding_window/
    inference/full_video/

For every processed video the following files are written into each approach subfolder:
    <video>_pred.nii.gz: predicted bolus mask volume (class labels, 0=background, 1=bolus, ...)
    <video>_gt.nii.gz: ground-truth mask volume (optional, see SAVE_GT_VOLUME)
    <video>_img.nii.gz: raw grayscale image volume (optional, see SAVE_IMAGE_VOLUME)

Additionally, each approach subfolder gets a metrics_per_video.csv, which includes all of the computed metrics and the
inference time per video plus a final MEAN row over all videos. If inference runs on all 5 folds, the config folder
receives mean_metrics_over_all_folds.csv, with one row per approach holding its mean of every metric over all 5 folds.
The metrics are computed by the shared src/evaluation_metrics.py module, so they are directly comparable to nnU-Net and
U-Mamba2 baselines.

Usage:
    python inference.py base_config 0  # validation for fold 0, all auto-discovered nf<N> variants (both approaches)
    python inference.py base_config  # validation for all 5 folds and all auto-discovered nf<N> variants
    python inference.py base_config --approach full_video  # validation, only the full-video approach
    python inference.py base_config --test --approach sliding_window --override training.num_frames=8  # test (pick ONE approach + ONE nf)
    python inference.py base_config 2 --checkpoint latest  # use latest instead of best checkpoint
    python inference.py base_config 0 --override training.num_frames=8  # validation, only the nf8 checkpoints

Note on num_frames: training.num_frames selects the checkpoint subfolder (nf<N>) and the sliding-window clip length.
It can be overridden per run with --override training.num_frames=<N> (e.g. 1/4/8/12). If it is NOT overridden,
validation inference auto-discovers every trained nf<N> folder under the config and runs them all.
--test always requires an explicit num_frames so the test score is never selected across nf variants. --test needs final_training checkpoint
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import SimpleITK as sitk
from PIL import Image
from omegaconf import OmegaConf, DictConfig
from networks.vfss_model import VFSSModel
from evaluation_metrics import compute_video_metrics, aggregate_metrics, PER_VIDEO_METRIC_KEYS


# --- Output configuration ---
# Which NIfTI volumes to write per video. The predicted mask is always required, while the raw image and ground-truth
# volumes are useful so that the inference folder is self-contained for the overlay script and visual comparison.
SAVE_PRED_VOLUME = True

# Saved ground truth mask volumes and image volumes once in config_nf1, therefore from now on leave them switched
# off at False to save storage:
SAVE_GT_VOLUME = False
SAVE_IMAGE_VOLUME = False



def get_config_path(config_name: str) -> Path:
    """
    Resolves the absolute path of the config file from its name and the /configs folder.

    Args:
        config_name: Name of the config file (no absolute path). Can have the .yaml extension, but does not have to.

    Returns:
        Absolute path of the config file.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """

    if not config_name.endswith(".yaml"):
        config_name = config_name + ".yaml"

    base_dir = Path(__file__).resolve().parent
    absolute_path = base_dir / "configs" / config_name

    if not absolute_path.exists():
        raise FileNotFoundError(f"Config file {config_name} does not exist in the /configs folder.\n"
                                f"Resolved absolute path: {absolute_path}")

    return absolute_path


def load_video_volumes(frame_indices: list[int], base_path: Path, remap_255_to_1: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads all frames and masks of a single video into a frame and a mask volume by stacking the frames along the
    temporal dimension.

    Args:
        frame_indices: Ordered list of absolute frame indices belonging to the video.
        base_path: The base directory containing the 'imgs' and 'masks' subfolders.
        remap_255_to_1: If True, mask pixel value 255 is remapped to class label 1 (corrected_dataset_raw_256x256 stores
            the bolus as 255 instead of 1).

    Returns:
        Tuple of:
            - raw_volume: uint8 array of shape (T, H, W) with the raw grayscale frames (0-255).
            - gt_volume: uint8 array of shape (T, H, W) with the integer class labels.

    Raises:
        FileNotFoundError: If an image or mask file does not exist.
    """
    raw_frames = []
    masks = []

    for frame_idx in frame_indices:
        # Construct paths directly from the provided base_path
        img_path = base_path / "imgs" / f"{frame_idx}.png"
        mask_path = base_path / "masks" / f"{frame_idx}_bolus.png"

        if not img_path.exists():
            raise FileNotFoundError(f"Frame not found: {img_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        with Image.open(img_path) as img:
            raw_frames.append(np.array(img.convert("L"), dtype=np.uint8))

        with Image.open(mask_path) as mask_img:
            mask = np.array(mask_img.convert("L"), dtype=np.uint8)
        if remap_255_to_1:
            mask[mask == 255] = 1
        masks.append(mask)

    raw_volume = np.stack(raw_frames, axis=0)  # (T, H, W)
    gt_volume = np.stack(masks, axis=0)  # (T, H, W)
    return raw_volume, gt_volume


def normalize_volume(raw_volume: np.ndarray, config: DictConfig) -> np.ndarray:
    """
    Normalizes a raw image volume identically to training.

    Supports the same schemes as VFSSDataset: per-video Z-score normalization (nnU-Net style, computed over the
    whole video) and rescaling to [0, 1].

    Args:
        raw_volume: uint8 array of shape (T, H, W) with raw grayscale pixel values.
        config: OmegaConf config object. Uses config.training.normalization.

    Returns:
        Normalized float32 numpy array of shape (T, H, W).

    Raises:
        ValueError: If the normalization scheme in the config is not supported.
    """
    frames = raw_volume.astype(np.float32)
    # The foundation models expect RescaleTo01 normalization, which is why ZScoreNormalization would be wrong here and is therefore commented out
    # if config.training.normalization == "ZScoreNormalization":
    #     mean = frames.mean()
    #     std = frames.std()
    #     frames -= mean
    #     frames /= (max(std, 1e-8))

    if config.training.normalization == "RescaleTo01":
        # Scaling to [0, 1] range for 8-bit input images (0-255)
        frames = frames / 255.0
    elif config.training.normalization == "MinMaxNormalization":
        # Min-max normalization to strictly span the [0, 1] range completely
        min_val = frames.min()
        max_val = frames.max()
        frames = (frames - min_val) / max(max_val - min_val, 1e-8)
    else:
        raise ValueError(f"Unknown normalization mode: {config.training.normalization}")

    return frames


@torch.no_grad()
def _predict_clip_probs(model: VFSSModel, clip: np.ndarray, device: torch.device) -> np.ndarray:
    """
    Runs the model on a single clip of arbitrary length and returns the per-frame softmax probabilities.

    The clip can be a short sliding-window clip or an entire video: the temporal model (Mamba) handles arbitrary
    sequence lengths, so the temporal length T is simply whatever is passed in. Note that feeding a whole video uses
    more memory than a short clip (longer Mamba sequence), especially for spatio-temporal / patch-based strategies.

    Args:
        model: Trained VFSSModel in eval mode.
        clip: Normalized float32 array of shape (T, H, W).
        device: Torch device to run inference on.

    Returns:
        float32 array of shape (num_classes, T, H, W) with class probabilities.
    """
    x = torch.from_numpy(clip).float().unsqueeze(0).to(device)  # (1, T, H, W)

    # Could try AMP if VRAM becomes a problem:
    # with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type=="cuda")):
    #     logits = model(x)  # (1, num_classes, T, H, W)

    logits = model(x)  # (1, num_classes, T, H, W)

    # Softmax is computed in float32 for numerical stability
    probs = torch.softmax(logits.float(), dim=1)[0]  # (num_classes, T, H, W)
    return probs.cpu().numpy()


@torch.no_grad()
def predict_video_sliding_window(model: VFSSModel, frames: np.ndarray, device: torch.device, num_frames: int) -> np.ndarray:
    """
    Runs the model over a full video using a stride-1 sliding window and averages the predictions.

    The window size (`num_frames`) strictly matches the clip length used during training to ensure the model
    evaluates the exact same temporal context. Softmax probabilities from overlapping clips are accumulated
    per frame to ensure robust predictions.

    Windowing strategy:
        - If the video is not longer than num_frames, it is predicted as a single clip with replication padding
          (repeating the last frame), identical to how short videos are padded during training. The padded frames
          are discarded afterwards.
        - Otherwise a stride-1 sliding window of length num_frames runs over the video, covering every frame,
          and the softmax probabilities are accumulated per frame.

    Args:
        model: Trained VFSSModel in eval mode.
        frames: Normalized float32 array of shape (T, H, W).
        device: Torch device to run inference on.
        num_frames: Clip length to use for inference (must match config.training.num_frames).

    Returns:
        uint8 array of shape (T, H, W) with the predicted class labels for every frame.
    """
    T, H, W = frames.shape

    # Short video: single clip with replication padding (matches training); padding is discarded afterwards
    if T <= num_frames:
        pad = num_frames - T
        # If pad=0, the video has the same length as num_frames and nothing has to be changed
        clip = frames if pad == 0 else np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)], axis=0)
        probs = _predict_clip_probs(model, clip, device)  # (num_classes, num_frames, H, W)

        # Cut away the padded predicted frames, which are not from interest, since they do not belong to the original video
        probs_of_interest = probs[:, :T]
        # Convert softmax probabilities into hard class labels (e.g., 0=background, 1=bolus, ...)
        predicted_labels = probs_of_interest.argmax(axis=0)  # axis=0 is the class dimension
        return predicted_labels.astype(np.uint8)  # (T, H, W)

    # Long video: stride=1 sliding window. Accumulating the softmax probabilities per frame
    prob_sum = None
    for start in range(0, T - num_frames + 1):  # stride 1
        clip = frames[start:start + num_frames]
        probs = _predict_clip_probs(model, clip, device)  # (num_classes, num_frames, H, W)
        if prob_sum is None:
            prob_sum = np.zeros((probs.shape[0], T, H, W), dtype=np.float32)
        # Accumulate softmax probabilities
        prob_sum[:, start:start + num_frames] += probs

    # Extract the final class labels by taking the argmax over the accumulated softmax probabilities.
    # Therefore, the most probable label (based on the temporal ensemble when stride < num_frames) is chosen.
    return prob_sum.argmax(axis=0).astype(np.uint8)  # (T, H, W)


def save_nifti(volume_thw: np.ndarray, out_path: Path) -> None:
    """
    Saves a (T, H, W) volume as a NIfTI file.

    The array is written so that SimpleITK's GetArrayFromImage returns it again as (T, H, W), matching the layout
    expected by scripts/visualize_bolus_nifti_to_video.py.

    Args:
        volume_thw: Array of shape (T, H, W).
        out_path: Destination .nii.gz path.
    """
    image = sitk.GetImageFromArray(volume_thw.astype(np.uint8))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out_path))


def write_metrics_csv(out_dir: Path, results: list[tuple[str, dict[str, float], float]]) -> dict[str, float]:
    """
    Writes the per-video metrics and inference times to metrics_per_video.csv and appends a NaN-aware MEAN row.

    The columns show the calculated metrics (see src/evaluation_metrics.py PER_VIDEO_METRIC_KEYS) followed by the
    inference time. The MEAN row averages every column NaN-aware, so a video whose boundary metrics are undefined
    does not invalidate the mean.

    Args:
        out_dir: Directory the CSV is written to.
        results: List of (video_name, metrics_dict, inference_time_s) tuples.

    Returns:
        The NaN-aware mean of every metric (plus inference_time_s) across all videos ({} if results is empty).
    """
    results_sorted = sorted(results, key=lambda r: r[0])  # Sort based on the video name

    csv_path = out_dir / "metrics_per_video.csv"
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_name"] + PER_VIDEO_METRIC_KEYS + ["inference_time_s"])
        for video_name, metrics, inference_time in results_sorted:
            writer.writerow([video_name] + [f"{metrics[k]}" for k in PER_VIDEO_METRIC_KEYS] + [f"{inference_time}"])

        if not results_sorted:
            return {}

        # NaN-aware mean metrics over all videos (the inference time is added to the dict to use the aggregate_metrics function just once)
        per_video_with_time = [{**metrics, "inference_time_s": inference_time} for _, metrics, inference_time in results_sorted]
        mean_metrics = aggregate_metrics(per_video_with_time)
        writer.writerow(["MEAN"] + [f"{mean_metrics[k]}" for k in PER_VIDEO_METRIC_KEYS] + [f"{mean_metrics['inference_time_s']}"])

    return mean_metrics


def run_inference(model: VFSSModel, videos: dict[str, list[int]], base_path: Path, config: DictConfig,
                  device: torch.device, out_dir: Path, remap_255_to_1: bool,
                  approaches_to_run: list[str]) -> dict[str, dict[str, float]]:
    """
    Runs inference over a set of videos with the requested approach(es) and writes predictions and the metrics CSV.

    Args:
        model: Trained VFSSModel in eval mode.
        videos: Mapping from video_name to its ordered list of frame indices.
        base_path: The base directory containing the 'imgs' and 'masks' subfolders for these videos.
        config: OmegaConf config object.
        device: Torch device.
        out_dir: Output directory for the inference results. One subfolder per requested approach is created inside it.
        remap_255_to_1: Whether to remap mask value 255 to label 1.
        approaches_to_run: Which approaches to run; a subset of ("sliding_window", "full_video").

    Returns:
        Mapping from approach name to its NaN-aware mean metrics dict across the videos.
    """
    num_frames = config.training.num_frames

    # One output subfolder per requested approach
    sub_dirs = {name: out_dir / name for name in approaches_to_run}

    # Overwrite check across the approach subfolders (only ask once)
    for sub_dir in sub_dirs.values():
        if sub_dir.exists() and any(sub_dir.iterdir()):
            print(f"Output directory '{sub_dir}' already contains files.")
            print(f"Existing predictions and CSV files will be overwritten!\n")
            if input("Press Enter to continue, any other key to abort: ") != "":
                print("Aborting.")
                sys.exit(0)
            break

    # Create the output subfolders
    for sub_dir in sub_dirs.values():
        sub_dir.mkdir(parents=True, exist_ok=True)

    num_classes = config.decoder.num_classes
    results = {name: [] for name in approaches_to_run}  # approach name -> list of (video_name, metrics_dict, inference_time_s)
    for i, (video_name, frame_indices) in enumerate(sorted(videos.items())):
        raw_volume, gt_volume = load_video_volumes(frame_indices, base_path, remap_255_to_1)
        frames_normalized = normalize_volume(raw_volume, config)

        stem = Path(video_name).stem  # removes file ending if present
        log_line = f"[{i + 1}/{len(videos)}] {video_name}: {len(frame_indices)} frames"
        for name in approaches_to_run:
            start_time = time.perf_counter()
            if name == "sliding_window":
                # stride-1 sliding window of num_frames frames (temporal ensemble over overlapping clips)
                pred_volume = predict_video_sliding_window(model, frames_normalized, device, num_frames)
            elif name == "full_video":
                # entire video as one clip (no windowing); per-frame argmax over the softmax probs
                pred_volume = _predict_clip_probs(model, frames_normalized, device).argmax(axis=0).astype(np.uint8)
            else:
                raise ValueError(f"Unknown inference approach: '{name}'. Use 'sliding_window' or 'full_video'.")
            inference_time = time.perf_counter() - start_time

            metrics = compute_video_metrics(pred_volume, gt_volume, num_classes)
            results[name].append((video_name, metrics, inference_time))

            if SAVE_PRED_VOLUME:
                save_nifti(pred_volume, sub_dirs[name] / f"{stem}_pred.nii.gz")
            if SAVE_GT_VOLUME:
                save_nifti(gt_volume, sub_dirs[name] / f"{stem}_gt.nii.gz")
            if SAVE_IMAGE_VOLUME:
                save_nifti(raw_volume, sub_dirs[name] / f"{stem}_img.nii.gz")

            log_line += (f" -> {name} 3D Dice: {metrics['3d_dice']} | HD95: {metrics['hd95']} | "
                         f"NSD: {metrics['nsd']} | Con. Comp. Mean: {metrics['pred_mean_components_per_frame']:.2f} "
                         f"(Std: {metrics['pred_std_components_per_frame']:.2f}) | Inference time: {inference_time:.2f}s")
        print(log_line)

    mean_metrics = {}
    for name in approaches_to_run:
        mean_metrics[name] = write_metrics_csv(sub_dirs[name], results[name])
        summary = mean_metrics[name]
        if summary:
            print(f"---> [{name}] Mean 3D Dice: {summary['3d_dice']} | Mean HD95: {summary['hd95']} | "
                  f"Mean NSD: {summary['nsd']} | Con. Comp. Mean: {summary['pred_mean_components_per_frame']:.2f}"
                  f" | Saved to: {sub_dirs[name]}")
    return mean_metrics



def load_model_checkpoint(model: VFSSModel, checkpoint_dir: Path, which: str, device: torch.device) -> None:
    """
    Loads a trained model state dict from a checkpoint into the model.

    Args:
        model: VFSSModel instance to load the weights into.
        checkpoint_dir: Directory containing best_checkpoint.pth and latest_checkpoint.pth.
        which: Either "best" or "latest".
        device: Torch device used as the map_location.

    Raises:
        FileNotFoundError: If the requested checkpoint file does not exist.
    """
    checkpoint_path = checkpoint_dir / f"{which}_checkpoint.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()


def main() -> None:
    """
    Parses arguments and runs validation or test inference.

    Validation mode (default): runs over the given fold, or all 5 folds if no fold is provided.
    Test mode (--test): runs over the test set using the final_training checkpoint.

    num_frames handling: if training.num_frames is set via --override, only that nf<N> variant runs. Otherwise
    (validation only) all trained nf<N> checkpoint folders under the config are auto-discovered and run through.
    --test requires an explicit num_frames so the test score cannot be selected across nf variants.

    Raises:
        ValueError: If --test is combined with a fold argument, or --test without an explicit num_frames override.
        FileNotFoundError: If required checkpoints or data files are missing.
    """
    parser = argparse.ArgumentParser(description="VFSS inference on validation folds or the test set.")
    parser.add_argument("config", type=str, help="Config file name in the /configs folder, e.g. base_config.")
    parser.add_argument("fold", type=int, nargs="?", default=None,
                        help="Optional fold index (0-4) for validation inference. If omitted, all 5 folds will run. "
                             "Not allowed together with --test.")
    parser.add_argument("--test", action="store_true",
                        help="Run inference on the test set using the final_training checkpoint.")
    parser.add_argument("--checkpoint", choices=["best", "latest"], default="best",
                        help="Which checkpoint to load (default: best).")
    parser.add_argument("--approach", choices=["sliding_window", "full_video", "both"], default=None,
                        help="Which inference approach(es) to run. Validation: defaults to 'both'. "
                             "Test (--test): must be a single approach (sliding_window or full_video); 'both' is "
                             "rejected so the test score cannot be cherry-picked after the fact (test-set selection).")
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                        help="OmegaConf overrides applied to the loaded config (mirrors train.py), e.g. "
                             "training.num_frames=8. num_frames selects both the nf<N> checkpoint folder and the "
                             "sliding-window clip length, so one config can be reused for nf1/nf4/nf8/nf12.")
    args = parser.parse_args()

    if args.test and args.fold is not None:
        raise ValueError("The fold argument is not allowed together with --test (test uses the final_training model).")

    if args.test and args.approach in (None, "both"):
        raise ValueError(
            "Test inference requires committing to a single --approach (sliding_window or full_video). "
            "Running both approaches on the test set and reporting the better score would be cheating. "
            "Decide which approach wins on the 5-fold validation results first."
        )

    # Resolve which approaches to run. Validation defaults to 'both'; for --test a single approach was enforced above.
    approach = args.approach or "both"
    approaches_to_run = ["sliding_window", "full_video"] if approach == "both" else [approach]

    config_path = get_config_path(args.config)
    config = OmegaConf.load(config_path)

    # Apply overrides (e.g. training.num_frames=8), identical to train.py, so a single config can be reused for
    # different num_frames. This determines both the nf<N> checkpoint folder and the sliding-window clip length below.
    if args.override:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.override))

    src_dir = Path(__file__).resolve().parent
    dataset_base = src_dir.parent / "Datasets" / "corrected_dataset_raw_256x256"
    dev_base = dataset_base / "dev"
    test_base = dataset_base / "test"
    config_checkpoints_dir = src_dir / "checkpoints" / config_path.stem

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")


    # Global frame_idx -> video_name mapping (covers both dev and test frames)
    df = pd.read_csv(dataset_base / "dataset_split_overview.csv")
    frame_to_video = dict(zip(df["frame_idx"], df["video_name"]))

    # Build the model once -> trained weights will be loaded later in load_model_checkpoint()
    model = VFSSModel(config).to(device)
    is_corrected_dataset = (dataset_base.name == "corrected_dataset_raw_256x256")

    # Determine which num_frames variant(s) to run:
    #   - if training.num_frames was set via --override -> exactly that one
    #   - else (validation only) -> auto-discover all trained nf<N> folders under the config's checkpoint dir
    # For --test a single num_frames is required (like --approach) so the test score cannot be selected across nf.
    num_frames_overridden = any(o.split("=", 1)[0].strip() == "training.num_frames" for o in args.override)
    if num_frames_overridden:
        num_frames_list = [int(config.training.num_frames)]
    elif args.test:
        raise ValueError(
            "Test inference requires committing to a single num_frames via --override training.num_frames=<N> "
            "(the value you selected on the validation results). Auto-running all nf<N> variants on the test set "
            "and reporting the best would be test-set model selection (cheating)."
        )
    else:
        num_frames_list = sorted(
            int(p.name[2:]) for p in config_checkpoints_dir.glob("nf*")
            if p.is_dir() and p.name[2:].isdigit()
        )
        if not num_frames_list:
            raise FileNotFoundError(
                f"No nf<N> checkpoint folders found under {config_checkpoints_dir}. Train first or pass "
                f"--override training.num_frames=<N>."
            )
    print(f"num_frames variant(s) to run: {num_frames_list}")

    for num_frames in num_frames_list:
        config.training.num_frames = num_frames  # drives both the nf<N> folder and the sliding-window clip length
        checkpoints_base = config_checkpoints_dir / f"nf{num_frames}"
        print(f"\n===== {config_path.stem}/nf{num_frames} =====")

        if args.test:
            # Inference on the TEST dataset using the final_training checkpoint
            checkpoint_dir = checkpoints_base / "final_training"
            print(f"Inference on the TEST dataset: {config_path.stem}/nf{num_frames}/final_training")
            load_model_checkpoint(model, checkpoint_dir, args.checkpoint, device)

            # Retrieves all frame indices of the test set and sorts them
            test_frame_indices = sorted(int(p.stem) for p in (test_base / "imgs").glob("*.png"))

            # Initialization of a test_videos dict. Keys: video names; Values: List of all belonging frame indices (per video name)
            # Example: {"Pt265_Visit1_fixed_014_002.mp4": [102, 103, 104, 105, ...], "Pt1526_Visit1_fixed_000.mp4": [501, 502, 503], ...}
            test_videos: dict[str, list[int]] = defaultdict(list)
            # Fill the test_videos dict:
            for frame_idx in test_frame_indices:
                test_videos[frame_to_video[frame_idx]].append(frame_idx)

            run_inference(model, dict(test_videos), test_base, config, device, checkpoint_dir / "inference",
                              is_corrected_dataset, approaches_to_run)
        else:
            # Inference on the VALIDATION dataset using one or all of the five folds (cross-validation)
            with open(dataset_base / "splits_final.json", "r") as f:
                splits = json.load(f)

            folds = [args.fold] if args.fold is not None else list(range(5))  # 5 because of the used 5-fold cross-validation
            fold_means = defaultdict(list)  # approach name -> per-fold mean metric dicts

            for fold in folds:
                checkpoint_dir = checkpoints_base / f"fold{fold}"
                print(f"Inference on the validation set: {config_path.stem}/nf{num_frames}/fold{fold}")
                load_model_checkpoint(model, checkpoint_dir, args.checkpoint, device)

                # val_video_names: List of all video names of the validation videos for this fold
                # Reformat the video_names from e.g. video_P4769-Visit1-fixed-002 to P4769_Visit1_fixed_002 (removing
                # video_ prefix and changing '-' to '_', since this is the necessary format in dataset_split_overview.csv)
                val_video_names = [name.replace("video_", "").replace("-", "_") + '.mp4' for name in splits[fold]["val"]]

                videos = {}
                for video_name in val_video_names:
                    frame_indices = sorted(df[df["video_name"] == video_name]["frame_idx"].tolist())
                    videos[video_name] = frame_indices

                fold_base_path = dev_base / f"fold{fold}"
                mean_metrics = run_inference(model, videos, fold_base_path, config, device,
                                             checkpoint_dir / "inference", is_corrected_dataset, approaches_to_run)
                for approach_name, metrics_dict in mean_metrics.items():
                    fold_means[approach_name].append(metrics_dict)

            if len(folds) == 5:
                # One row per approach with its NaN-aware mean of every metric across all 5 folds.
                csv_path = checkpoints_base / "mean_metrics_over_all_folds.csv"
                metric_columns = PER_VIDEO_METRIC_KEYS + ["inference_time_s"]
                with open(csv_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["approach"] + metric_columns)
                    for approach_name, per_fold_dicts in fold_means.items():
                        overall = aggregate_metrics(per_fold_dicts)
                        writer.writerow([approach_name] + [f"{overall[k]}" for k in metric_columns])
                        print(f"Overall metrics across {len(per_fold_dicts)} folds [{approach_name}]: \n"
                              f"3D Dice={overall['3d_dice']} | HD95={overall['hd95']} | NSD={overall['nsd']} | "
                              f"Con. Comp. Mean={overall['pred_mean_components_per_frame']}")
                print(f"Saved per-approach mean metrics to: {csv_path}")


if __name__ == "__main__":
    main()
