"""
This script converts the directory structure located in SOURCE_DIR_BASE into two nnUNet-compatible datasets:

1. DATASET_2D_NAME (e.g. Dataset102_Bolus2D)
   Frame-by-frame dataset using individual 2D PNG images.

2. DATASET_3D_NAME (e.g. Dataset103_Bolus3D)
   Volume-based dataset where frames from the same video are stacked into 3D NIfTI volumes.

The script:
    - Reads dataset metadata (video_name per frame_idx) from a CSV overview file
    - Reconstructs fold/test partitions to generate splits_final.json for nnUNet
    - Generates nnUNet directory structures
    - Converts images from 24 bits to 8 bit (grayscale) and converts/corrects masks
    - Creates dataset.json files for nnUNet
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import SimpleITK as sitk


# --- CONFIGURATION ---

SOURCE_DIR_BASE = Path("../../../Datasets/corrected_dataset_raw_256x256")
CSV_PATH = SOURCE_DIR_BASE / "dataset_split_overview.csv"

OUTPUT_BASE_2D = Path("../../frame-by-frame models/nnUNet2d/nnUNet_raw")
OUTPUT_BASE_3D = Path("nnUNet_raw")

DATASET_2D_NAME = "Dataset_Loeschen_nicht_benoetigt"
DATASET_3D_NAME = "Dataset105_Bolus3D_256x256"

OUT_2D = OUTPUT_BASE_2D / DATASET_2D_NAME
OUT_3D = OUTPUT_BASE_3D / DATASET_3D_NAME

# -----------------------------------------------------------


def convert_image(img_path: Path, is_mask: bool = False) -> np.ndarray:
    """Load and normalize an image or mask.

    Images are converted to single-channel arrays. If the image contains
    multiple channels (e.g., RGB), only the first channel is used.

    For mask images, all positive pixel values are converted to label `1`
    in order to satisfy nnUNet's requirement for consecutive label indices
    starting at zero.

    Args:
        img_path: Path to the input PNG image.
        is_mask: Whether the image is a segmentation mask.

    Returns:
        A single-channel NumPy array containing the processed image.
    """
    img = Image.open(img_path).convert("L")
    img = np.array(img)

    if is_mask:
        img = (img > 0).astype(np.uint8)

    return img


def main() -> None:
    """Generate nnUNet-compatible 2D and 3D datasets.

    The function performs the following steps:

    1. Load the dataset overview CSV.
    2. Determine the dataset partition (fold/test) for each frame.
    3. Create nnUNet directory structures.
    4. Generate the 2D frame-wise dataset.
    5. Generate the 3D volume dataset grouped by video.
    6. Write dataset.json and splits_final.json files for both datasets.
        -> dataset.json for nnUNet_raw and splits_final.json for nnUNet_preprocessed

    The generated datasets strictly preserve the predefined folds to prevent information leakage during training.
    """

    # -------------------------------------------------------------------------
    # Step 1: Save partition (test, fold0-5) for every frame
    # -------------------------------------------------------------------------

    frame_to_partition = {}
    num_folds = 5
    for fold in range(num_folds):
        fold_dir = SOURCE_DIR_BASE / "dev" / f"fold{fold}" / "imgs"

        if fold_dir.exists():
            for img_path in fold_dir.glob("*.png"):
                frame_idx = int(img_path.stem)
                frame_to_partition[frame_idx] = {
                    "type": "fold",
                    "fold_idx": fold,
                }

    test_dir = SOURCE_DIR_BASE / "test" / "imgs"

    if test_dir.exists():
        for img_path in test_dir.glob("*.png"):
            frame_idx = int(img_path.stem)
            frame_to_partition[frame_idx] = {"type": "test"}

    # -------------------------------------------------------------------------
    # Step 2: Create nnUNet directory structures
    # -------------------------------------------------------------------------

    for dataset_dir in [OUT_2D, OUT_3D]:
        (dataset_dir / "imagesTr").mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labelsTr").mkdir(parents=True, exist_ok=True)
        (dataset_dir / "imagesTs").mkdir(parents=True, exist_ok=True)  # created for later to evaluate model
        (dataset_dir / "labelsTs").mkdir(parents=True, exist_ok=True)  # created for later to evaluate model

    train_cases_2d = []
    train_cases_3d = []

    splits_2d = [{"train": [], "val": []} for _ in range(num_folds)]
    splits_3d = [{"train": [], "val": []} for _ in range(num_folds)]

    # -------------------------------------------------------------------------
    # Step 3: Build the 2D dataset
    # -------------------------------------------------------------------------

    df = pd.read_csv(CSV_PATH)

    print("\n--- Processing 2D dataset (frame-wise) ---")

    for _, row in df.iterrows():
        frame_idx = row["frame_idx"]

        if frame_idx not in frame_to_partition:
            continue

        partition = frame_to_partition[frame_idx]
        is_test = partition["type"] == "test"

        if is_test:
            sub_path = SOURCE_DIR_BASE / "test"
        else:
            sub_path = SOURCE_DIR_BASE / "dev" / f"fold{partition['fold_idx']}"

        src_img = sub_path / "imgs" / f"{frame_idx}.png"
        src_mask = sub_path / "masks" / f"{frame_idx}_bolus.png"

        if not (src_img.exists() and src_mask.exists()):
            continue

        case_id = f"frame_{frame_idx:06d}"  # e.g. 56 -> 000056

        if is_test:
            target_img = OUT_2D / "imagesTs" / f"{case_id}_0000.png"  # nnUNet specific _0000 for channel 0 (in this
            # case this is the only existing channel, because there is no e.g. T1-MRT and T2-MRT...)
            target_mask = OUT_2D / "labelsTs" / f"{case_id}.png"  # only for later evaluation
        else:
            target_img = OUT_2D / "imagesTr" / f"{case_id}_0000.png"
            target_mask = OUT_2D / "labelsTr" / f"{case_id}.png"

        img_arr = convert_image(src_img)
        Image.fromarray(img_arr).save(target_img)

        mask_arr = convert_image(src_mask, is_mask=True)
        Image.fromarray(mask_arr).save(target_mask)

        if not is_test:
            train_cases_2d.append(case_id)
            fold_idx = partition["fold_idx"]

            # Every fold or image is only once used as validation and otherwise as training data (e.g. for 5-fold
            # cross-validation 4x as training and 1x as validation), which is important to create the
            # splits_final.json for nnUNet (such that nnUNet does not create it automatically)
            for f in range(num_folds):
                if f == fold_idx:
                    splits_2d[f]["val"].append(case_id)
                else:
                    splits_2d[f]["train"].append(case_id)

    # -------------------------------------------------------------------------
    # Step 4: Build the 3D dataset
    # -------------------------------------------------------------------------

    print("\n--- Processing 3D dataset (video volumes) ---")

    video_groups = df.groupby("video_name")

    for video_name, group in video_groups:
        frames = group.sort_values("frame_idx")

        first_frame = frames["frame_idx"].iloc[0]

        if first_frame not in frame_to_partition:
            continue

        partition = frame_to_partition[first_frame]
        is_test = partition["type"] == "test"

        if is_test:
            sub_path = SOURCE_DIR_BASE / "test"
        else:
            sub_path = SOURCE_DIR_BASE / "dev" / f"fold{partition['fold_idx']}"

        clean_video_name = video_name.replace(".mp4", "").replace("_", "-")  # '_' is nnUNets way to detect channels,
        # e.g. frame_idx_0000, therefore _ is replaced by - here to be safe (video_name often ends with _000)
        case_id = f"video_{clean_video_name}"

        img_vol = []  # stacks all images of the same video inside of one list
        mask_vol = []  # stacks all masks of the same video inside of one list

        for f_idx in frames["frame_idx"]:
            src_img = sub_path / "imgs" / f"{f_idx}.png"
            src_mask = sub_path / "masks" / f"{f_idx}_bolus.png"

            if src_img.exists() and src_mask.exists():
                img_vol.append(convert_image(src_img))
                mask_vol.append(convert_image(src_mask, is_mask=True))

        if len(img_vol) == 0:
            continue

        img_volume = np.stack(img_vol, axis=0)
        mask_volume = np.stack(mask_vol, axis=0)

        # Turns the numpy array into an SimpleITK object, which is smarter than a simple numpy array, because it can
        # store information like the spacing between pixels
        img_sitk = sitk.GetImageFromArray(img_volume)
        mask_sitk = sitk.GetImageFromArray(mask_volume)

        # Setting the spacing to 1 in all dimensions to simulate isotropic pseudo 3D-volume (2D + time)
        img_sitk.SetSpacing((1.0, 1.0, 1.0))  # might have to change depth value if nnUNet does not generalizes well
        mask_sitk.SetSpacing((1.0, 1.0, 1.0))

        if is_test:
            sitk.WriteImage(img_sitk, str(OUT_3D / "imagesTs" / f"{case_id}_0000.nii.gz"))
            sitk.WriteImage(mask_sitk, str(OUT_3D / "labelsTs" / f"{case_id}.nii.gz"))  # <-- NEW
        else:
            sitk.WriteImage(img_sitk, str(OUT_3D / "imagesTr" / f"{case_id}_0000.nii.gz"))
            sitk.WriteImage(mask_sitk, str(OUT_3D / "labelsTr" / f"{case_id}.nii.gz"))

            train_cases_3d.append(case_id)
            fold_idx = partition["fold_idx"]

            for f in range(num_folds):
                if f == fold_idx:
                    splits_3d[f]["val"].append(case_id)
                else:
                    splits_3d[f]["train"].append(case_id)

    # -------------------------------------------------------------------------
    # Step 5: Generate dataset metadata
    # -------------------------------------------------------------------------

    print("\n--- Generating dataset.json and splits_final.json for 2D and 3D ---")

    # For 2d
    dataset_json_2d = {
        "channel_names": {"0": "grayscale_xray"},
        "labels": {"background": 0, "bolus": 1},
        "numTraining": len(train_cases_2d),
        "file_ending": ".png",
    }

    with open(OUT_2D / "dataset.json", "w") as f:
        json.dump(dataset_json_2d, f, indent=4)

    with open(OUT_2D / "splits_final.json", "w") as f:
        json.dump(splits_2d, f, indent=4)


    # Now for 3d
    dataset_json_3d = {
        "channel_names": {"0": "grayscale_xray"},
        "labels": {"background": 0, "bolus": 1},
        "numTraining": len(train_cases_3d),
        "file_ending": ".nii.gz",
    }

    with open(OUT_3D / "dataset.json", "w") as f:
        json.dump(dataset_json_3d, f, indent=4)

    with open(OUT_3D / "splits_final.json", "w") as f:
        json.dump(splits_3d, f, indent=4)


    print(f"Output directory 2D: {OUTPUT_BASE_2D.absolute()}")
    print(f"Output directory 3D: {OUTPUT_BASE_3D.absolute()}")


if __name__ == "__main__":
    main()