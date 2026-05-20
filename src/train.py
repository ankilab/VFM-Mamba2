"""
This script serves as the central training loop. Training should be able to continue from checkpoint.

Additionally, try to use more than 2 classes (bolus vs background), because for later the model should also be
capable of doing multiple class segmentation.

Call of the script (later on HPC via bash script):
    python train.py base_config 0
    python train.py base_config.yaml 0 (should also work with .yaml ending)
    The 0 at the end is the fold. So I want to train fold 0 to fold 4 (5 folds).
"""

import argparse
from pathlib import Path
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from dataset import VFSSDataset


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


def main() -> None:
    """Main function: Reads arguments and runs training with config specific parameters.

    Call examples:
        - train.py base_config 0
        - train.py base_config.yaml 0
        - train.py second_config 1
        - train.py best_config.yaml (no fold idx, because final_training: true in best_config.yaml file and therefore no cross-validation, but final training on all folds)

    Raises:
        ValueError: If the fold index is set, but final_training=true in the config file.
        ValueError: If the fold index is missing, but final_traning=false in the config file.
    """
    # TODO: Edited PyCharm run configuration under Run -> Edit Configurations -> Script parameters --> set to: base_config 0 (just for testing purpose, remove later)

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="name of the config file, which is stored in the "
                                                 "/configs folder, e.g. base_config.yaml or just base_config")
    # Fold index is an own argument, because it can therefore be dynamically changed in the bash script for HPC
    parser.add_argument("fold", type=int, nargs="?", default=None,
                        help="Optional (not allowed if final_training=true in the config yaml file): Fold index for "
                             "cross validation, e.g. 0")

    args = parser.parse_args()

    fold_idx = args.fold
    config_path = get_config_path(args.config)
    config = OmegaConf.load(config_path)


    # Validate consistency between fold_idx argument and final_training parameter in the yaml file
    if config.training.final_training and fold_idx is not None:
        raise ValueError("Fold argument was provided but final_training=true in the config file. "
                     "Remove the fold argument or set final_training=false. Fold argument is only for cross-validation.")
    if not config.training.final_training and fold_idx is None:
        raise ValueError("Fold argument is required when final_training=false in the config file. "
                     "Provide a fold index (0-4) or set final_training=true in the yaml file.")


    print("Using configuration:", args.config, "for training:\n")  # TODO: Those print statements also have to be logged into a file automatically
    print(OmegaConf.to_yaml(config))
    print(100 * "#")


    # Create directory in checkpoints with the same name of the config yaml file to save the model weights
    base_dir = Path(__file__).resolve().parent
    if config.training.final_training:
        checkpoint_dir = base_dir / "checkpoints" / config_path.stem / "final_training"
    else:
        checkpoint_dir = base_dir / "checkpoints" / config_path.stem / f"fold{fold_idx}"

    if checkpoint_dir.exists():
        print(f"\nCheckpoint directory already exists: {checkpoint_dir}")
        print("Training will resume from the latest checkpoint if available.")
    else:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nCreated new checkpoint directory: {checkpoint_dir}")


    if config.training.final_training:
        # Final training on all folds, therefore no split into train and validation data
        train_dataset = VFSSDataset(config, fold_idx=None, split="all")
        val_dataloader = None
    else:
        train_dataset = VFSSDataset(config, fold_idx, split="train")
        val_dataset = VFSSDataset(config, fold_idx, split="val")
        val_dataloader = DataLoader(val_dataset, batch_size=config.training.batch_size, shuffle=False, num_workers=4)

    # The DataLoader takes care of retrieving so many clips, until he hase one complete batch
    train_dataloader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True, num_workers=4)  # TODO: Try num_workes=0 if a problem occurs during training


    # TODO: Implement early stopping?
    # TODO: Probably use AMP: automatic mixed precision
    # TODO: Use cuda
    for epoch in range(config.training.num_epochs):
        for batch in train_dataloader:
            # TODO: Assure/check that only frames that belong together (which are from the same video) appear in (T, H, W)
            frames, masks = batch  # frames: (16, T, H, W) <- batch_size=16 and T=Time=8 for example
            # print(batch)

            # Forward pass

            # Backward pass

        # Calculate validation loss on validation data after gradient update for every epoch
        if val_dataloader is not None:  # only use validation data for cross-validation, not for final_training, because then all folds are used for training
            for batch in val_dataloader:
                # Forward pass (no backward pass)
                pass



if __name__ == "__main__":
    main()