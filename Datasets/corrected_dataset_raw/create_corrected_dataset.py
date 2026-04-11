"""
This script corrects the dataset <old_dataset_complete_raw>. The problem was, that the Patient with ID Pt265 occurred
with different videos in the train, but also in the val folder. Therefore, data leakage would occur during training,
which means the model would learn anatomical structures instead only learning to segment the bolus. Therefore, this
script created a new dataset and CSV file with the corrected splits.
"""

import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd


# Path to the folder that contains the raw dataset before splitting
SOURCE_DIR = Path("../old_dataset_complete_raw/before_split")

# CSV file containing the frames for each video
CSV_PATH = SOURCE_DIR / "data_overview_before_split.csv"

# Source folders for images and masks
SOURCE_IMGS = SOURCE_DIR / "imgs"
SOURCE_MASKS = SOURCE_DIR / "masks"

# Target dataset directory
TARGET_DIR = SOURCE_DIR.parent.parent / "corrected_dataset_raw"

# Split configuration
TEST_SIZE_PERCENTAGE = 0.15  # is only an approximation
N_FOLDS = 5
RANDOM_SEED = 42

# -----------------------------------------------------------


def extract_patient_id(video_name: str) -> str:
    """Extract and normalize the patient ID from a video name.

    The dataset contains inconsistent prefixes such as: \n
    - Pt3708 \n
    - PT1692 <- capital 'T' \n
    - P4769 <- no 't' \n

    This function extracts the numeric part of the ID and
    normalizes it to the format "Pt<ID>".

    Args:
        video_name (str): Name of the video file.

    Returns:
        str: Normalized patient ID (e.g. "Pt3708").
    """

    # Take the first part before an underscore
    prefix = video_name.split("_")[0]

    # Extract all digits from this prefix
    digits = "".join(char for char in prefix if char.isdigit())

    if digits:
        return f"Pt{digits}"

    # Fallback (should normally never happen)
    return prefix


def main() -> None:
    """Split the dataset into test and development folds.

    The split is performed on patient level to ensure that frames from
    the same patient do not appear in different dataset partitions.
    """

    if not CSV_PATH.exists():
        print(f"ERROR: CSV file not found at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)

    # ---------------------------------------------------------
    # 1. Extract patient IDs
    # ---------------------------------------------------------

    df["patient_id"] = df["video_name"].apply(extract_patient_id)

    unique_patients = df["patient_id"].unique()
    n_patients = len(unique_patients)

    print(f"Found patients: {n_patients}")
    print(f"Found frames: {len(df)}")

    # ---------------------------------------------------------
    # 2. Shuffle patients
    # ---------------------------------------------------------

    np.random.seed(RANDOM_SEED)
    np.random.shuffle(unique_patients)

    # ---------------------------------------------------------
    # 3. Create test / dev split (patient level)
    # ---------------------------------------------------------

    n_test = int(n_patients * TEST_SIZE_PERCENTAGE)

    test_patients = unique_patients[:n_test]
    dev_patients = unique_patients[n_test:]

    print(f"Patients in test set: {len(test_patients)}")
    print(f"Patients in dev set: {len(dev_patients)}")

    # ---------------------------------------------------------
    # 4. Split dev patients into folds
    # ---------------------------------------------------------

    folds = np.array_split(dev_patients, N_FOLDS)

    # Map each patient to its dataset destination
    patient_destination = {}

    for patient in test_patients:
        patient_destination[patient] = {"type": "test"}

    for fold_idx, fold_patients in enumerate(folds):
        for patient in fold_patients:
            patient_destination[patient] = {
                "type": "fold",
                "fold_idx": fold_idx,
            }

    # ---------------------------------------------------------
    # 5. Copy files into the new folder structure
    # ---------------------------------------------------------

    print(f"\nCreating folder structure in: {TARGET_DIR}")

    if TARGET_DIR.exists():
        print("Note: Target directory already exists. Files may be overwritten.")

    copy_count = 0
    missing_count = 0

    for i, row in df.iterrows():
        patient = row["patient_id"]
        frame_idx = row["frame_idx"]

        dest_info = patient_destination.get(patient)
        if dest_info is None:
            print("Check this case!")
            continue

        # Determine dataset subfolder
        if dest_info["type"] == "test":
            sub_path = Path("test")
        else:
            sub_path = Path("dev") / f"fold{dest_info['fold_idx']}"

        target_imgs_dir = TARGET_DIR / sub_path / "imgs"
        target_masks_dir = TARGET_DIR / sub_path / "masks"

        # Create directories if necessary
        os.makedirs(target_imgs_dir, exist_ok=True)
        os.makedirs(target_masks_dir, exist_ok=True)

        img_filename = f"{frame_idx}.png"
        mask_filename = f"{frame_idx}_bolus.png"

        src_img_path = SOURCE_IMGS / img_filename
        src_mask_path = SOURCE_MASKS / mask_filename

        dst_img_path = target_imgs_dir / img_filename
        dst_mask_path = target_masks_dir / mask_filename

        # Copy files if both image and mask exist
        if src_img_path.exists() and src_mask_path.exists():
            shutil.copy2(src_img_path, dst_img_path)
            shutil.copy2(src_mask_path, dst_mask_path)
            copy_count += 1
        else:
            missing_count += 1

    output_csv_path = TARGET_DIR / "dataset_split_overview.csv"
    df.to_csv(output_csv_path, index=False)

    print(f"Dataset split overview saved to: {output_csv_path}")

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print(f"Done! Successfully copied: {copy_count} pairs")

    if missing_count > 0:
        print(f"WARNING: {missing_count} files were not found.")

    print(f"New dataset is located at: {TARGET_DIR}")

    print("IMPORTANT: The dataset split was performed on a patient level to prevent data leakage. Because different "
          "patients may have different numbers of videos or frames, the resulting test set might not be exactly 15% of "
          "the total dataset. Please check the final dataset distribution to ensure that the test set size is "
          "approximately as intended.")


if __name__ == "__main__":
    main()
