"""
Dataset module for VFSS bolus segmentation.

VFSSDataset builds a clip index during __init__ and loads individual clips on-the-fly when __getitem__ is
called by the DataLoader. No images are loaded into memory during initialization.

Normalization:
    Applies nnU-Net-identical z-score normalization or RescaleTo01 normalization.

Augmentation:
    Applied only for split="train" and split="all" using the batchgeneratorsv2 library.
    The same spatial transformation is applied to all T frames of the clip simultaneously to preserve temporal consistency.

Expected dataset structure:
    Datasets/corrected_dataset_raw_256x256/dev/fold{0-4}/imgs/{frame_idx}.png
    Datasets/corrected_dataset_raw_256x256/dev/fold{0-4}/masks/{frame_idx}_bolus.png

Splits for cross-validation are loaded from splits_final.json (identical file used for nnU-Net baseline).
The CSV file dataset_split_overview.csv maps frame_idx -> video_name.
"""
import torch
from torch.utils.data import Dataset
from omegaconf import DictConfig  # only for type hint in init method
from pathlib import Path
import json
import pandas as pd
import numpy as np
from PIL import Image

# Imports to use nnU-Net's data augmentations:
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from typing import Union, Tuple, List
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform


class VFSSDataset(Dataset):
    def __init__(self, config: DictConfig, fold_idx: int | None, split: str) -> None:
        """
        Initializes the dataset by building a clip index from the given fold and split.

        Does not load any images into memory. Builds a list of clips during initialization, where each clip is
        a list of absolute frame indices. A clip is then loaded into memory on-the-fly by __getitem__.

        Args:
            config: OmegaConf config object containing data and training parameters.
            fold_idx: Fold index for 5-fold cross-validation (0-4). Must be None if split="all". The data with fold
                    index fold_idx is used as the validation set, while all other folds are used as the training set.
            split: Can be "train", "val", or "all". "all" is used for final training on all folds combined (no validation set).

        Raises:
            ValueError: If split is not one of "train", "val", "all".
            ValueError: If split="all" but fold_idx is not None.
            ValueError: If split is "train" or "val" but fold_idx is None.
            ValueError: If fold_idx is not between 0 and 4.
        """
        if split not in ("train", "val", "all"):
            raise ValueError(f"split must be 'train', 'val', or 'all', got '{split}'")
        if split == "all" and fold_idx is not None:
            raise ValueError("fold_idx must be None when split='all'.")
        if split in ("train", "val") and fold_idx is None:
            raise ValueError("fold_idx must be provided when split='train' or 'val'.")
        if fold_idx is not None and not (0 <= fold_idx <= 4):
            raise ValueError("fold_idx must be between 0 and 4")


        self.config = config
        self.fold_idx = fold_idx
        self.split = split  # can be "train", "val" or "all"
        self.apply_data_augmentation = (split in ("train", "all"))  # only does data augmentation if split is train or all, not validation
        self.num_frames = config.training.num_frames  # might delete and use directly from self.config


        # Build paths relative to this file so they work locally and on HPC
        base_dir = Path(__file__).resolve().parent.parent
        dataset_base = base_dir / "Datasets" / "corrected_dataset_raw_256x256"
        self.dataset_dev_base = dataset_base / "dev"
        # The dev folder contains 5 folders/folds. Each fold has an imgs and masks folder.
        self.frame_vid_relationship_csv_path = dataset_base / "dataset_split_overview.csv"
        self.cv_splits_path = dataset_base / "splits_final.json"

        important_video_names = self._get_video_names_for_split()

        # This precomputes a list of all possible clips once during initialization of VFSSDataset() (no images are
        # loaded here; images will be loaded just for specific clip, when the DataLoader asks for it):
        self.clips = self._build_clip_index(important_video_names)

        # Also only once during initialization: Build dict which shows in which fold each frame_idx is
        self.frame_to_fold_mapping = self._build_frame_to_fold_mapping()

        # Stores the mapping from frame_idx to video_name, such that the DataLoader does not have to open the CSV file every time
        df = pd.read_csv(self.frame_vid_relationship_csv_path)
        self.frame_to_video_mapping = dict(zip(df['frame_idx'], df['video_name']))

        # Disabled ZScoreNormalization, because  the foundation models need RescaleTo01 normalization!
        # Calculate mean and stddev for every video in case of normalization: "ZScoreNormalization"
        # if self.config.training.normalization == "ZScoreNormalization":
        #     self.video_stats = self._calculate_video_stats(important_video_names)

        # Build augmentation pipeline once (only used during training)
        if self.apply_data_augmentation:
            self.transform = self._get_training_transforms(
                patch_size=(self.num_frames, 256, 256),
                rotation_for_DA=(-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi),  # rotate not more than ±30°
                mirror_axes=(2,),  # Applies mirroring only along the x-axis (otherwise e.g. mirroring the y-axis would
                # lead to an unnatural upside-down head or mirroring the z-axis would lead to a reversed video, where the bolus flows back to the mouth)
                do_dummy_2d_data_aug=True  # Important for temporal consistency
            )


    def __len__(self) -> int:  # expected function from the Pytorch DataLoader in train.py
        """
        Returns the total number of clips available in this dataset split (called by the DataLoader).

        This is not the number of images, but the number of possible clips. Each clip consists of ``num_frames``
        consecutive frames from the same video.

        Returns:
            Total number of clips across all videos in this split.
        """
        return len(self.clips)


    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:  # expected function from the Pytorch DataLoader in train.py
        """
        Loads and returns a single clip with its corresponding segmentation masks.

        Called automatically by the PyTorch DataLoader. Loads num_frames consecutive frames from disk,
        normalizes them, and applies data augmentation depending on ``self.apply_data_augmentation``.

        Args:
            idx: Index of the clip in the ``self.clips`` list.

        Returns:
            Tuple of:
                - frames_tensor: Tensor of shape (T, H, W), which holds T=num_frames consecutive frames.
                - masks_tensor: Tensor of shape (T, H, W), which holds T=num_frames segmentation labels (0=background, 1=bolus).
        """
        list_of_image_indices = self.clips[idx]  # has length num_frames

        # Load the actual images and masks into a tensor
        frames_tensor, masks_tensor = self._load_imgs_and_masks_for_clip(list_of_image_indices)

        # Data Augmentation happens only for training data
        if self.apply_data_augmentation:
            frames_tensor, masks_tensor = self._data_augmentation(frames_tensor, masks_tensor)

        # return frames_tensor, masks_tensor
        return frames_tensor.contiguous(), masks_tensor.long().contiguous()


    def _get_video_names_for_split(self) -> list[str]:
        """
        Reads through the splits_final.json file and takes the important data from the fold_idx.
        Changes the video_name string in the list by removing the 'video_' prefix and converting the name to the same
        scheme as in the dataset_split_overview.csv list.

        If split is "all", it combines the 'train' and 'val' data for the given fold_idx to return the complete dataset.
        This is important if final_training=true, which is used after cross-validation.

        Returns:
            A list of formatted video names, which are used for training or validation.
        """
        with open(self.cv_splits_path, "r") as file:
            splits_data = json.load(file)


        if self.split == "all":  # in this case, all training and validation data should be returned (because final_training=true)
            # Since train + val in any single fold covers the whole dataset (stored like that in splits_final.json)
            fold_data = splits_data[0]  # just taking fold 0, could also take any other fold
            specific_split_video_names = fold_data['train'] + fold_data['val']
        else:
            # Accesses e.g. only the train video_names from fold 2 out of splits_final.json
            fold_data = splits_data[self.fold_idx]  # train and val data from specific fold_idx
            specific_split_video_names = fold_data[self.split]


        # Reformat the video_names from e.g. video_P4769-Visit1-fixed-002 to P4769_Visit1_fixed_002 (removing video_
        # prefix and changing '-' to '_', since this is the necessary format in self.frame_vid_relationship_csv_path
        formatted_video_names = [name.replace("video_", "").replace("-", "_") + '.mp4' for name in specific_split_video_names]

        return formatted_video_names


    def _build_clip_index(self, formatted_video_names: list[str]) -> list[list[int]]:
        """
        Pre-computes all valid consecutive frame sequences for every video during init.

        Reads the dataset overview CSV, filters for the relevant videos in the current split, and generates clips of
        length ``num_frames``. Applies replication padding (repeating the last frame) if a video is shorter than ``num_frames``.

        Example with ``num_frames=4`` and ``stride=1``:
        [0, 1, 2, 3],
        [1, 2, 3, 4],
        ...
        [2561, 2562, 2563, 2563]  <- padding if the video length is shorter than num_frames (video length is in this case 3)

        Args:
            formatted_video_names: List of video names belonging to the current split (e.g., train or val).
                Can also be a list of all video_names, if split="all" (final_training=true).

        Returns:
            A list where each element is a list of absolute frame indices representing a single clip.
        """
        all_clips = []

        df = pd.read_csv(self.frame_vid_relationship_csv_path)
        # Keeps only the interesting rows, which means only these from the current train or val split (based on formatted_video_names)
        df_filtered = df[df['video_name'].isin(formatted_video_names)].copy()

        # Sorting to make sure that frame indices are always increasing within each video
        df_filtered = df_filtered.sort_values(by=['video_name', 'frame_idx'])

        video_to_frames = df_filtered.groupby('video_name')['frame_idx']  # groups the data into groups of the same video_name
        video_with_frames_dict = video_to_frames.apply(list).to_dict()  # Results in a dict, e.g.: {"Video_A.mp4": [100, 101, 102], "Video_B.mp4": [200, 201], ...}


        # Construct clips of length num_frames:
        num_frames = self.num_frames
        for video_name, frames in video_with_frames_dict.items():
            num_frames_in_video = len(frames)

            # Video is shorter than num_frames -> Use replication padding
            if num_frames_in_video < num_frames:
                missing = num_frames - num_frames_in_video
                # Repeat the very last frame 'missing' times
                padded_clip = frames + [frames[-1]] * missing
                all_clips.append(padded_clip)

            # Video is long enough -> Sliding window with stride to generate multiple clips out of the video
            else:
                num_possible_clips = num_frames_in_video - num_frames + 1

                for start_idx in range(0, num_possible_clips, self.config.training.stride):  # range(start, stop, step)
                    # Slice exactly 'num_frames' elements from the list
                    clip_sequence = frames[start_idx: start_idx + num_frames]
                    all_clips.append(clip_sequence)

        return all_clips


    def _build_frame_to_fold_mapping(self) -> dict[int, int]:
        """
        Builds a mapping from frame index to fold index by scanning the dev directory.

        Each frame is in exactly one fold directory (fold0 to fold4).
        This mapping is used in _load_imgs_and_masks_for_clip to find the correct path.

        Returns:
            Dict mapping frame_idx (int) to fold_idx (int).
        """
        frame_to_fold = {}
        for fold_idx in range(5):
            imgs_dir = self.dataset_dev_base / f"fold{fold_idx}" / "imgs"
            if imgs_dir.exists():
                for img_path in imgs_dir.glob("*.png"):
                    frame_idx = int(img_path.stem)
                    frame_to_fold[frame_idx] = fold_idx
        return frame_to_fold


    def _calculate_video_stats(self, important_video_names: list[str]) -> dict[str, dict[str, float]]:
        """
        Calculates mean and standard deviation for each video in the current split.

        Loads all frames of each video to compute statistics over the full video, identical to nnU-Net's
        ZScoreNormalization which normalizes per volume. Called once during __init__.
        These stats are used in _normalization() in case of ZScoreNormalization.

        Args:
            important_video_names (list[str]): List of important (current split) video names.

        Returns:
            Dict mapping video_name to {"mean": float, "std": float}.
        """
        video_stats = {}

        df = pd.read_csv(self.frame_vid_relationship_csv_path)

        for video_name in important_video_names:
            frame_indices = df[df['video_name'] == video_name]['frame_idx'].tolist()
            frames = []

            for frame_idx in sorted(frame_indices):
                fold_idx = self.frame_to_fold_mapping[frame_idx]
                img_path = self.dataset_dev_base / f"fold{fold_idx}" / "imgs" / f"{frame_idx}.png"

                if not img_path.exists():
                    raise FileNotFoundError(f"Frame not found: {img_path}")

                frame = np.array(Image.open(img_path).convert("L"), dtype=np.float32)
                frames.append(frame)

            all_frames = np.stack(frames, axis=0)
            video_stats[video_name] = {
                "mean": all_frames.mean(),
                "std": all_frames.std(),
            }

        return video_stats


    def _load_imgs_and_masks_for_clip(self, list_of_image_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Loads frames and masks for a single clip from disk and returns them as tensors.

        Applies nnU-Net-identical z-score normalization to frames. Masks are not normalized.

        Args:
            list_of_image_indices (list[int]): List of absolute frame indices of length num_frames,
                e.g. [100, 101, 102, 103] for a clip of 4 frames.

        Returns:
            Tuple of:
                - frames_tensor: Normalized tensor of shape (T, H, W).
                - masks_tensor: Tensor of shape (T, H, W) with values 0 or 1 (for bolus vs. background segmentation).
                  For multi-class segmentation the values are between 0 and num_classes - 1.

        Raises:
            FileNotFoundError: If the image or mask file does not exist.
        """
        frames = []
        masks = []

        for frame_idx in list_of_image_indices:
            fold_idx = self.frame_to_fold_mapping[frame_idx]
            fold_path = self.dataset_dev_base / f"fold{fold_idx}"

            img_path = fold_path / "imgs" / f"{frame_idx}.png"
            mask_path = fold_path / "masks" / f"{frame_idx}_bolus.png"

            if not img_path.exists():
                raise FileNotFoundError(f"Frame not found: {img_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"Mask not found: {mask_path}")

            # Frames: loads as uint8, then convert to float32 for normalization (to store the exact values)
            with Image.open(img_path) as img:
                frame = np.array(img.convert("L"), dtype=np.float32).copy()

            # Masks: Pixel values directly represent class labels (0=background, 1=bolus, 2=... for future classes)
            with Image.open(mask_path) as mask_img:
                mask = np.array(mask_img.convert("L"), dtype=np.uint8).copy()


            # For the dataset corrected_dataset_raw_256x256, it currently stores background as 0s and bolus as 255.
            # Therefore, I change the mask value of 255 to 1 (which is how it should be stored normally directly in the database)
            if self.dataset_dev_base.parent.name == "corrected_dataset_raw_256x256":
                mask[mask == 255] = 1

            frames.append(frame)
            masks.append(mask)

        # Stack list of (H, W) arrays to (T, H, W)
        frames = np.stack(frames, axis=0)
        masks = np.stack(masks, axis=0)

        # Get the video_name from the first frame in our clip
        current_video_name = self.frame_to_video_mapping[list_of_image_indices[0]]
        frames_normalized = self._normalization(frames, video_name=current_video_name)

        frames_tensor = torch.from_numpy(frames_normalized).float().clone()
        masks_tensor = torch.from_numpy(masks).long().clone()  # long is important, e.g. because pytorch loss functions expect long=int64
        return frames_tensor, masks_tensor


    def _normalization(self, frames: np.ndarray, video_name: str) -> np.ndarray:
        """
        Normalizes frames using the normalization scheme specified in the config.

        Supports two normalization modes:
            - ZScoreNormalization: Subtracts per-video mean and divides by per-video std, identical to nnU-Net's
              ZScoreNormalization. Stats are precomputed over the full video in __init__ to match nnU-Net's behavior
              of normalizing the whole volume before patch extraction.
            - RescaleTo01: Divides by 255 to scale 8-bit pixel values to [0, 1].

        Args:
            frames: Float32 numpy array of shape (T, H, W) with raw pixel values.
            video_name: Name of the video this clip belongs to. Used to look up precomputed per-video
                statistics for ZScoreNormalization.

        Returns:
            Normalized float32 numpy array of shape (T, H, W).

        Raises:
            ValueError: If the normalization scheme in config is not supported.
        """
        # The foundation models expect RescaleTo01 normalization, which is why ZScoreNormalization would be wrong here and is therefore commented
        # if self.config.training.normalization == "ZScoreNormalization":
        #     # ZScoreNormalization is the same normalization that has been used with the baseline nnU-Net
        #     # https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/preprocessing/normalization/default_normalization_schemes.py
        #     # ZScoreNormalization has to be done over the whole video (not for the clip or frame), therefore the values
        #     # are calculated in the init method for each video (nnU-Net loads the whole video, normalizes it as a whole,
        #     # and then it extracts the patches)
        #     video_stats = self.video_stats[video_name]
        #     mean = video_stats["mean"]
        #     std = video_stats["std"]
        #
        #     frames -= mean
        #     frames /= (max(std, 1e-8))

        if self.config.training.normalization == "RescaleTo01":
            # Scaling to [0, 1] range for 8-bit input images (0-255)
            frames = frames / 255.0
        else:
            raise ValueError(f"Unknown normalization mode: {self.config.training.normalization}")

        return frames


    def _data_augmentation(self, frames: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Applies nnU-Net identical data augmentation to frames and masks.

        Augmentation must be applied identically across all frames in a clip. Otherwise, independent per-frame
        augmentations like rotations would cause unnatural motion artifacts (e.g., jitter).

        Args:
            frames: Normalized frames of shape (T, H, W).
            masks: Segmentation masks of shape (T, H, W).

        Returns:
            Augmented frames and masks, both of shape (T, H, W).
        """
        # # -----------------------------------------------------------
        # # Plot code (to plot original vs augmented frames and masks for a quick check)
        # orig_frames_plot = frames.clone()
        # orig_masks_plot = masks.clone()
        # # -----------------------------------------------------------

        # (T, 256, 256) -> Adding channel dimension for the data augmentation functions: (Channel, T, 256, 256)
        data_dict = {
            "image": frames.unsqueeze(0).contiguous(),
            "segmentation": masks.unsqueeze(0).contiguous()
        }

        # Apply the exact nnU-Net pipeline
        augmented_dict = self.transform(**data_dict)

        # Remove channel dimension again (Channel, T, 256, 256) -> (T, H, W)
        frames_aug = augmented_dict["image"].squeeze(0).contiguous()
        masks_aug = augmented_dict["segmentation"].squeeze(0).contiguous()

        # # ====================================================================
        # # Plot code: (to plot original vs augmented frames and masks for a quick check)
        # import matplotlib.pyplot as plt
        # T = orig_frames_plot.shape[0]  # number of frames of the clip
        #
        # fig, axes = plt.subplots(4, T, figsize=(T * 2.5, 10))
        # fig.suptitle(f"Plot to check the temporal consistency (Clip length: {T} frames)", fontsize=16, fontweight='bold')
        #
        # for t in range(T):
        #     axes[0, t].imshow(orig_frames_plot[t].cpu().numpy(), cmap='gray')
        #     axes[0, t].set_title(f"Orig Frame {t}")
        #     axes[0, t].axis('off')
        #
        #     axes[1, t].imshow(frames_aug[t].cpu().numpy(), cmap='gray')
        #     axes[1, t].set_title(f"Aug Frame {t}")
        #     axes[1, t].axis('off')
        #
        #     axes[2, t].imshow(orig_masks_plot[t].cpu().numpy(), cmap='gray')
        #     axes[2, t].set_title(f"Orig Mask {t}")
        #     axes[2, t].axis('off')
        #
        #     axes[3, t].imshow(masks_aug[t].cpu().numpy(), cmap='gray')
        #     axes[3, t].set_title(f"Aug Mask {t}")
        #     axes[3, t].axis('off')
        #
        # plt.tight_layout()
        # plt.show()
        # # ==================================================================

        return frames_aug, masks_aug


    # The following function is a copy with modifications from nnU-Netv2 https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py
    @staticmethod
    def _get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
    ) -> BasicTransform:
        """
        Constructs the data augmentation pipeline exactly as in nnU-Net. Only change is the moving down of
        transforms.append(Convert2DTo3DTransform()) such that e.g. GaussianBlurTransform is applied on per-frame and
        does not blur along the time dimension. The function has been cleaned up for the current pipeline by removing
        cascade, regions and deep supervision.
        """
        transforms = []
        if do_dummy_2d_data_aug:
            ignore_axes = (0,)
            transforms.append(Convert3DTo2DTransform())
            patch_size_spatial = patch_size[1:]
        else:
            patch_size_spatial = patch_size
            ignore_axes = None
        transforms.append(
            SpatialTransform(
                patch_size_spatial, patch_center_dist_from_border=0, random_crop=False, p_elastic_deform=0,
                p_rotation=0.2,
                rotation=rotation_for_DA, p_scaling=0.2, scaling=(0.7, 1.4), p_synchronize_scaling_across_axes=1,
                bg_style_seg_sampling=False  # , mode_seg='nearest'
            )
        )

        # NR: This Convert2DTo3DTransform has been moved further down, such that e.g. GaussianBlurTransform does not
        # operate along the time dimension. Without that change, it also led to a padding error during gaussian blur for num_frames<4.
        # if do_dummy_2d_data_aug:
        #     transforms.append(Convert2DTo3DTransform())

        transforms.append(RandomTransform(
            GaussianNoiseTransform(
                noise_variance=(0, 0.1),
                p_per_channel=1,
                synchronize_channels=True
            ), apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5, benchmark=True
            ), apply_probability=0.2
        ))

        # NR: Moved to here (now directly after the GaussianBlur) so that GaussianNoise and GaussianBlur stay per-frame
        # (2D, no blurring/leaking across the time axis), while brightness/contrast/low-res/gamma run in 3D (uniform per clip).
        if do_dummy_2d_data_aug:
            transforms.append(Convert2DTo3DTransform())

        transforms.append(RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.75, 1.25)),
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))
        transforms.append(RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.75, 1.25)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))

        transforms.append(RandomTransform(
            SimulateLowResolutionTransform(
                scale=(0.5, 1),
                synchronize_channels=False,
                synchronize_axes=True,
                ignore_axes=ignore_axes,
                allowed_channels=None,
                p_per_channel=0.5
            ), apply_probability=0.25
        ))
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=1,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=0,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.3
        ))
        if mirror_axes is not None and len(mirror_axes) > 0:
            transforms.append(
                MirrorTransform(
                    allowed_axes=mirror_axes
                )
            )

        transforms.append(
            RemoveLabelTansform(-1, 0)
        )

        return ComposeTransforms(transforms)