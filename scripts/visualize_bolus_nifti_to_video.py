"""
NIfTI Volume to MP4 Video with optional bolus mask / bolus border overlay.

Two modes depending on configuration:

1. Only INPUT_VOLUME is set (INPUT_VOLUME_MASK = None):
   Converts the NIfTI volume directly to a grayscale MP4 video.

2. Both INPUT_VOLUME and INPUT_VOLUME_MASK are set:
   Converts the NIfTI volume to a grayscale MP4 video with the binary
   bolus mask overlaid in magenta on every frame.

In both cases the output video has exactly the same resolution as the
source frames stored in the NIfTI volume.
"""
import numpy as np
import SimpleITK as sitk
import cv2
from pathlib import Path


# --- CONFIGURATION ---

# Watch out to use the same video for INPUT_VOLUME AND INPUT_VOLUME_MASK, otherwise the bolus segmentation gets mapped
# on another (false) video. Set INPUT_VOLUME_MASK=None to only generate a video without the bolus segmentation overlay.

# INPUT_VOLUME = r"C:\Users\nick-\OneDrive\UNI\Masterarbeit\Master Thesis Code\Baseline models\temporal models\nnUNet3d\nnUNet_raw\Dataset105_Bolus3D_256x256\imagesTr\video_Pt4182-Visit1-fixed-006_0000.nii.gz"
INPUT_VOLUME = r"C:\Users\nick-\OneDrive\UNI\Masterarbeit\Master Thesis Code\Baseline models\temporal models\nnUNet3d\nnUNet_raw\Dataset105_Bolus3D_256x256\imagesTr\video_Pt4281-Visit2-fixed-000_0000.nii.gz"


# Ground truth experted annoted bolus segmentation:
# INPUT_VOLUME_MASK = r"C:\Users\nick-\OneDrive\UNI\Masterarbeit\Master Thesis Code\Baseline models\temporal models\nnUNet3d\nnUNet_preprocessed\Dataset105_Bolus3D_256x256\gt_segmentations\video_Pt4182-Visit1-fixed-006.nii.gz"

# nnUNet Dataset105 p08 trained bolus segmentation - Dice Score: 0.9265 so really good:
# INPUT_VOLUME_MASK = r"C:\Users\nick-\OneDrive\UNI\Masterarbeit\Master Thesis Code\Baseline models\temporal models\nnUNet3d\nnUNet_results\Dataset105_Bolus3D_256x256\nnUNetTrainer__nnUNetPlans__3d_fullres_b16_p08\fold_0\validation\video_Pt4182-Visit1-fixed-006.nii.gz"

# nnUNet Dataset105 p08 trained bolus segmentation - Dice Score: 0.498 -> this is the worst Dice Score that happend for p08 over all folds
INPUT_VOLUME_MASK = r"C:\Users\nick-\OneDrive\UNI\Masterarbeit\Master Thesis Code\Baseline models\temporal models\nnUNet3d/nnUNet_results/Dataset105_Bolus3D_256x256/nnUNetTrainer__nnUNetPlans__3d_fullres_b16_p08/fold_2/validation/video_Pt4281-Visit2-fixed-000.nii.gz"

# INPUT_VOLUME_MASK = None  # use this None, to only generate the normal video without an overlayed bolus segmentation


input_volume_base_path = Path(INPUT_VOLUME).name.split('.')[0]  # results e.g. in "video_Pt4281-Visit2-fixed-000_0000"
OUTPUT_VIDEO = fr"generated_videos/bolus_overlay_{input_volume_base_path}.mp4"

# Video settings
FPS = 15  # Frames per second for the output video
MASK_ALPHA = 0.2  # Opacity of the magenta mask overlay (0.0 - 1.0) (not the border)
MAGENTA_COLOR = (255, 0, 255)  # RGB color for the bolus overlay (converted to BGR internally)

# =============================================================================


def load_nifti_volume(filepath: str) -> np.ndarray:
    """Load a NIfTI volume via SimpleITK directly as a uint8 NumPy array (H, W, T).

    Args:
        filepath: Path to the .nii or .nii.gz file.

    Returns:
        NumPy array of shape (H, W, T).

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If the resulting array is not 3-dimensional.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"NIfTI file not found: {filepath}")

    image = sitk.ReadImage(str(filepath))
    data = sitk.GetArrayFromImage(image).astype(np.uint8)

    # Transpose from (T, H, W) to (H, W, T), so the last axis is the frame/time dimension.
    data = np.transpose(data, (1, 2, 0))

    print(f"Shape (H, W, T): {data.shape}, min: {data.min():.2f}, max: {data.max():.2f}")

    if data.ndim != 3:
        raise ValueError(f"Expected a 3D volume (H x W x T) after transposing, got shape: {data.shape}")

    return data


def apply_magenta_overlay(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Overlay a binary mask in magenta onto a BGR frame.

    A semi-transparent (controlled by alpha) mask keeps the underlying anatomy visible.
    A morphological edge is drawn at full opacity to clearly delineate the bolus boundary.

    Args:
        frame_bgr: Original frame in BGR format, shape (H, W, 3), uint8.
        mask: Binary mask, shape (H, W), where values > 0 indicate bolus.
        alpha: Blending factor for the filled overlay (0 = invisible, 1 = solid).

    Returns:
        Blended BGR frame with magenta bolus overlay, uint8, shape (H, W, 3).
    """
    magenta_bgr = (MAGENTA_COLOR[2], MAGENTA_COLOR[1], MAGENTA_COLOR[0])

    # Only relevant when alpha is not 0 (overlays the mask with an opacity)
    bolus_pixels = mask > 0
    overlay = frame_bgr.copy()
    overlay[bolus_pixels] = magenta_bgr
    blended = cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0)


    # Draws a full-opacity boundary edge along the inner border of the mask, such that the outline stays within the
    # original segmentation and does not make the bolus appear larger than it actually is. This is done via first
    # erosion, then subtracting original mask - erosion result = border.
    mask_uint8 = bolus_pixels.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(mask_uint8, kernel, iterations=2)  # 2 times erosion, therefore border width equals 2
    edge_pixels = (mask_uint8 - eroded) > 0
    blended[edge_pixels] = magenta_bgr

    return blended


def write_video(original_volume: np.ndarray, output_path: str, fps: int, mask_volume: np.ndarray | None = None) -> None:
    """Write a NIfTI volume as an MP4 video, with an optional mask overlay.

    The output resolution matches the source frames exactly (H x W). If a mask volume is provided, the bolus is
    highlighted in magenta on every frame. Otherwise, a plain grayscale video is produced.

    Args:
        original_volume: Grayscale X-Ray volume, shape (H, W, n_frames).
        output_path: Destination path for the output .mp4 file.
        fps: Frame rate of the output video.
        mask_volume: Optional binary segmentation mask, shape (H, W, n_frames). Pass None to produce a plain grayscale video.

    Raises:
        ValueError: If mask spatial dimensions do not match the original volume.
        RuntimeError: If OpenCV cannot open the VideoWriter for the given path.
    """

    if mask_volume is not None and original_volume.shape != mask_volume.shape:
        raise ValueError(f"Volume dimensions differ: original {original_volume.shape} vs mask {mask_volume.shape}")

    H, W, n_frames = original_volume.shape
    mode = "bolus overlay" if mask_volume is not None else "plain grayscale X-Ray"
    print(f"- Mode: {mode} \n- Size (H,W): {H}x{W} \n- Frames: {n_frames} \n- FPS: {fps}")

    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {output_path}")

    for t in range(n_frames):
        frame_grayscale = original_volume[:, :, t]
        frame_bgr = cv2.cvtColor(frame_grayscale, cv2.COLOR_GRAY2BGR)

        if mask_volume is not None:
            frame_bgr = apply_magenta_overlay(frame_bgr, mask_volume[:, :, t], alpha=MASK_ALPHA)

        writer.write(frame_bgr)

    writer.release()


def main() -> None:
    """Main entry point: load volume(s) and render the video.

    Full pipeline:
    1. Load the original VFSS X-Ray NIfTI volume via SimpleITK.
    2. Optionally load the binary mask NIfTI volume via SimpleITK.
    3. Render an MP4 video -> plain grayscale or with magenta bolus overlay.
    """
    print("=" * 60)
    print("NIfTI to MP4 Video Generator")
    print("=" * 60)

    print("\n1. Loading original X-Ray volume...")
    original_volume = load_nifti_volume(INPUT_VOLUME)

    mask_volume = None
    if INPUT_VOLUME_MASK is not None:
        print("\n2. Loading binary mask volume...")
        mask_volume = load_nifti_volume(INPUT_VOLUME_MASK)
    else:
        print("\n2. No mask provided -> producing plain grayscale video.")

    print("\nRendering MP4 video...")
    write_video(original_volume=original_volume, output_path=OUTPUT_VIDEO, fps=FPS, mask_volume=mask_volume)

    print("\n" + "=" * 60)
    print("Video generation finished!")
    print(f"Output: {OUTPUT_VIDEO}")
    print("=" * 60)


if __name__ == "__main__":
    main()