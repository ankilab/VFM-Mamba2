"""
This script loads VFSS videos, which are stored as Nifti volumes and uses nnU-Nets data augmentation.
Check if I also use normalization from nnU-Net!

Use corrected_dataset_raw and use dataset_split_overview.csv to see which images belong to which video, and use
splits_final.json from nnUNet_preprocessed to use the same videos in the folds (for fair comparison with nnUNet)
"""
from torch.utils.data import Dataset
from omegaconf import DictConfig  # only for type hint in init method

class VFSSDataset(Dataset):
    def __init__(self, config: DictConfig, fold_idx: int | None, split: str) -> None:
        self.config = config
        self.fold_idx = fold_idx
        self.split = split  # can be "train", "val" or "all"
        self.augmentation = (split == "train")  # only does data augmentation if split is train, not validation
        self.num_frames = config.training.num_frames  # might delete and use directly from self.config
