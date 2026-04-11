"""
This script iterates through the folder <corrected_dataset_raw> and keeps all of its subfolders. It changes the image
and mask size from 512x512 to 256x256, because this leads to a four times reduction in the memory footprint and is
needed to get all the training data on a single GPU.

Rescaling is done by using these methods: \n
- For images: Area-based Interpolation (cv2.INTER_AREA), which in this case (512x512 -> 256x256) is just an average of four neighboring pixels
- For masks: Nearest Neighbor Interpolation is used (cv2.INTER_NEAREST)

Additionally, the imgs in <corrected_dataset_raw> are stored as 24-bit RGB; however, since these are only greyscale,
this script converts them directly to 8-bit.
"""
from pathlib import Path
import cv2
import numpy as np


# Path to the folder that contains the corrected raw dataset with subfolders for dev and test
SOURCE_DIR = Path("../corrected_dataset_raw")

# Path to the target folder where the rescaled dataset will be written (mirrors SOURCE_DIR structure)
TARGET_DIR = Path("../corrected_dataset_raw_256x256")

# Target spatial dimensions for all images and masks
TARGET_SIZE = (256, 256)


def rescale_image(image_path: Path, target_path: Path) -> None:
    """Loads a 24-bit X-Ray image, converts it to 8-bit grayscale and rescales it to the TARGET_SIZE.

    Area-based interpolation (cv2.INTER_AREA) is used to preserve important details and avoid
    aliasing artifacts during downsampling.

    Args:
        image_path: Path to the source image file (24-bit color PNG).
        target_path: Path where the rescaled 8-bit grayscale image will be saved.

    Raises:
        ValueError: If the loaded image is None.
    """
    # Load image in color mode to handle 24-bit color PNGs
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Convert 24-bit color to 8-bit grayscale (x-ray images are only grayscale)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Downsample using area-based interpolation, which is optimal for reducing spatial resolution
    rescaled = cv2.resize(gray, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target_path), rescaled)


def rescale_mask(mask_path: Path, target_path: Path) -> None:
    """Loads a binary mask (values 0 and 1) and rescales it to TARGET_SIZE.

    Nearest neighbor interpolation (cv2.INTER_NEAREST) is used to ensure that
    no interpolated intermediate values are introduced into the binary mask.

    Args:
        mask_path: Path to the source mask file (8-bit grayscale PNG, values 0 and 1).
        target_path: Path where the rescaled mask will be saved.

    Raises:
        ValueError: If the loaded mask is None.
    """
    # Load mask as grayscale to preserve raw binary pixel values (0 and 1)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError(f"Could not read mask: {mask_path}")

    # Downsample using nearest neighbor, which preserves binary label values without interpolation
    rescaled = cv2.resize(mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

    # Verify that the binary mask only consists of 0s (black) and 255s (white)
    unique_values = np.unique(rescaled)
    if not set(unique_values).issubset({0, 255}):
        raise ValueError(f"Mask {mask_path} contains unexpected values after rescaling: {unique_values}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target_path), rescaled)


def process_dataset(source_dir: Path, target_dir: Path) -> None:
    """Iterates through the dataset directory and rescales all images and masks.
    The full subfolder structure of source_dir is mirrored in target_dir.

    Args:
        source_dir: Root directory of the source dataset (e.g. corrected_dataset_raw).
        target_dir: Root directory where the rescaled dataset will be written.

    Raises:
        FileNotFoundError: If source_dir does not exist.
    """
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    # Collect all PNG files recursively under source_dir (sorted just to let it the script run in an ordered way and for reproducibility)
    all_files = sorted(source_dir.rglob("*.png"))

    print(f"Found {len(all_files)} PNG files in '{source_dir}'")

    processed_images = 0
    processed_masks = 0

    for source_file in all_files:
        # Compute the mirrored path in the target directory
        relative_path = source_file.relative_to(source_dir)
        target_file = target_dir / relative_path

        parent_folder_name = source_file.parent.name

        if parent_folder_name == "imgs":
            rescale_image(source_file, target_file)
            processed_images += 1
        elif parent_folder_name == "masks":
            rescale_mask(source_file, target_file)
            processed_masks += 1
        else:
            print("This case should not happen right now. Check", source_file)


    print(f"Done. Rescaled {processed_images} images and {processed_masks} masks.")


if __name__ == "__main__":
    process_dataset(SOURCE_DIR, TARGET_DIR)
