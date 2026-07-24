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
import logging
import csv
import time
from pathlib import Path
import torch
from omegaconf import OmegaConf
from torch import optim, nn
from torch.utils.data import DataLoader
from dataset import VFSSDataset
from networks.vfss_model import VFSSModel
from utils.visualize_training_progress import plot_training_progress
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.utils import one_hot


def setup_logger(log_file_path: Path) -> logging.Logger:
    """
    Sets up a logger, which writes to both a log file and to the console with timestamps.

    Args:
        log_file_path (Path): Path to the log file

    Returns:
        The configured logger object.
    """
    logger = logging.getLogger("VFSS_Training")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

        # Logger to write into log file
        file_handler = logging.FileHandler(log_file_path, mode='a')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Console Handler to write into terminal
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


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


def count_parameters(model: nn.Module) -> int:
    """
    Counts the number of trainable parameters in a PyTorch model.

    Args:
        model (nn.Module): The PyTorch model or sub-module to inspect.

    Returns:
        int: The total number of parameters that require gradients.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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

    # Catch arguments as overrides to change the num_frames tag easily in the bash script without creating a new config file for each num_frames test
    parser.add_argument("overrides", nargs=argparse.REMAINDER,
                        help="OmegaConf overrides, e.g. training.num_frames=8")

    args = parser.parse_args()

    fold_idx = args.fold
    config_path = get_config_path(args.config)
    config = OmegaConf.load(config_path)

    # If additional arguments like training.num_frames=8 have been set, the config object gets overwritten to be up to date
    if args.overrides:
        cli_config = OmegaConf.from_dotlist(args.overrides)
        config = OmegaConf.merge(config, cli_config)

    # Validate consistency between fold_idx argument and final_training parameter in the yaml file
    if config.training.final_training and fold_idx is not None:
        raise ValueError("Fold argument was provided but final_training=true in the config file. "
                         "Remove the fold argument or set final_training=false. Fold argument is only for cross-validation.")
    if not config.training.final_training and fold_idx is None:
        raise ValueError("Fold argument is required when final_training=false in the config file. "
                         "Provide a fold index (0-4) or set final_training=true in the yaml file.")

    # Create directory in checkpoints with the same name of the config yaml file to save the model weights
    base_dir = Path(__file__).resolve().parent
    nf_folder = f"nf{config.training.num_frames}"
    if config.training.final_training:
        checkpoint_dir = base_dir / "checkpoints" / config_path.stem / nf_folder / "final_training"
    else:
        checkpoint_dir = base_dir / "checkpoints" / config_path.stem / nf_folder / f"fold{fold_idx}"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Sets up logger to write into log file and into terminal
    logger = setup_logger(checkpoint_dir / "training.log")

    logger.info(f"Using configuration: {args.config} for training:")
    logger.info(OmegaConf.to_yaml(config))
    logger.info(100 * "#")


    # Additional csv file to write train and val loss
    metrics_csv_path = checkpoint_dir / "metrics.csv"
    if not metrics_csv_path.exists():
        with open(metrics_csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Epoch", "Train_Loss", "Val_Loss", "Val_Dice", "Duration_min"])


    if config.training.final_training:
        # Final training on all folds, therefore no split into train and validation data
        train_dataset = VFSSDataset(config, fold_idx=None, split="all")
        val_dataloader = None
    else:
        train_dataset = VFSSDataset(config, fold_idx, split="train")
        val_dataset = VFSSDataset(config, fold_idx, split="val")
        val_dataloader = DataLoader(val_dataset, batch_size=config.training.batch_size, shuffle=False, num_workers=4, pin_memory=True)  # pin_memory=True for fast RAM to VRAM transfer

    # The DataLoader takes care of retrieving so many clips, until he hase one complete batch
    train_dataloader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)  # TODO: Try num_workes=0 if a problem occurs during training
    # drop_last=True drops the last batch if it would not be a full batch of batch_size to ensure safer training

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")


    # ----- LOSS (DiceCE or only CE) -----
    loss_type = config.training.loss

    if loss_type == "DiceCE":
        criterion = DiceCELoss(
            include_background=False,  # Ignores the background class for the dice calculation
            to_onehot_y=True,  # Converts a single-channel mask (0/1) into 2 binary channels to match the model's logits
            softmax=True,  # Does Softmax inside the function
            batch=True,  # as in nnU-Net (sums over the entire batch)
            lambda_dice=1.0,  # 1:1 weighting between dice loss and CE loss
            lambda_ce=1.0
        )
        logger.info("Loss: DiceCELoss with batch=True and 1:1 weighting")
    elif loss_type in ["CrossEntropyLoss", "CE"]:
        criterion = nn.CrossEntropyLoss()
        logger.info("Loss: standard CrossEntropyLoss")
    else:
        raise ValueError(f"Unknown loss specified in config: {loss_type} (must be 'CrossEntropyLoss' or 'DiceCE')")
    # ---------------

    # AMP (Automatic Mixed Precision)
    scaler = torch.amp.GradScaler(device='cuda')  # ensures that small gradients are not rounded to zero, but get multiplied with a large number to ensure they can be used for the backward pass

    vfss_model = VFSSModel(config).to(device)
    logger.info(f"Foundation model parameters: {count_parameters(vfss_model.foundation_model)}")
    logger.info(f"Decoder parameters: {count_parameters(vfss_model.decoder)}")
    logger.info(f"Mamba parameters: {count_parameters(vfss_model.temporal_model)}")
    logger.info(f"Total trainable parameters: {count_parameters(vfss_model)}")

    optimizer = optim.AdamW(vfss_model.parameters(), lr=config.training.lr, weight_decay=0.01)  # I could try a higher weight_decay than the default 0.01

    val_dice_metric = DiceMetric(include_background=False, reduction="mean")

    start_epoch = 0
    train_losses = []
    val_losses = []
    val_dice_scores = []
    best_val_loss = float('inf')

    early_stopping_patience = config.training.get("early_stopping_patience", 50)
    epochs_no_improve = 0


    latest_checkpoint_path = checkpoint_dir / "latest_checkpoint.pth"
    best_checkpoint_path = checkpoint_dir / "best_checkpoint.pth"

    # Load checkpoint if it exists to resume training
    if latest_checkpoint_path.exists():
        logger.info(f"Checkpoint found! Loading: {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=device, weights_only=False)
        vfss_model.load_state_dict(checkpoint["model_state_dict"], strict=False)  # strict False because the frozen foundation model weights are not saved anymore
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_epoch = checkpoint["epoch"]
        train_losses = checkpoint.get("train_losses", [])
        val_losses = checkpoint.get("val_losses", [])
        val_dice_scores = checkpoint.get("val_dices", [])
        best_val_loss = checkpoint.get("best_val_loss", float('inf'))
        epochs_no_improve = checkpoint.get("epochs_no_improve", 0)

        if epochs_no_improve >= early_stopping_patience:
            logger.info("The early stopping limit has already been reached in a previous run. Terminating script.")
            return

        logger.info(f"Resuming training from epoch {start_epoch + 1}...")
    else:
        logger.info(f"Starting new training, because no checkpoint was found.\nCreated new checkpoint directory: {checkpoint_dir}")


    # TODO implement checkpoint saving every save_every_n_epochs epochs
    first_run = True
    for epoch in range(start_epoch, config.training.num_epochs):
        epoch_start_time = time.time()
        logger.info(f"EPOCH: {epoch + 1}/{config.training.num_epochs}")

        # ----- TRAINING -----
        # Switches to train mode (e.g., BatchNorm2d updates statistics like mean and variance)
        vfss_model.train()
        total_epoch_train_loss = 0.0

        for batch in train_dataloader:
            frames, masks = batch  # frames: (16, T, H, W) <- batch_size=16 and T=Time=8 for example

            # Move data to device (GPU)
            frames = frames.to(device)
            masks = masks.to(device)

            if first_run:
                logger.info(f"Frames shape: {frames.shape}")
                logger.info(f"Masks shape: {masks.shape}")
                first_run = False

            optimizer.zero_grad()  # resets accumulated old gradients from the previous batch

            # Add dimension for MONAI's DiceCELoss: (B, T, H, W) -> (B, 1, T, H, W)
            if isinstance(criterion, DiceCELoss):
                masks = masks.unsqueeze(1)

            # during forward pass, autocast casts layers to fp16 or fp32, depending on the operation
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = vfss_model(frames)
                loss = criterion(logits, masks)


            scaler.scale(loss).backward()  # scaler scales up the loss before backward pass to prevent fp16 underflow
            scaler.step(optimizer)  # scaler takes the artificially enlarged gradients and scales them back down
            scaler.update()  # the scaler updates its scale factor for the next iteration

            total_epoch_train_loss += loss.item()

        avg_train_loss = total_epoch_train_loss / len(train_dataloader)
        train_losses.append(avg_train_loss)

        # ----- VALIDATION -----
        avg_val_loss = None
        avg_val_dice = None
        is_best = False

        # Calculate validation loss on validation data after gradient update for every epoch
        if val_dataloader is not None:  # only use validation data for cross-validation, not for final_training, because then all folds are used for training
            vfss_model.eval()
            total_epoch_val_loss = 0.0

            with torch.no_grad():
                for batch in val_dataloader:
                    frames, masks = batch
                    frames = frames.to(device)
                    masks = masks.to(device)

                    if isinstance(criterion, DiceCELoss):
                        masks = masks.unsqueeze(1)

                    # Forward pass (no backward pass)
                    with torch.autocast(device_type=device.type, dtype=torch.float16):
                        logits = vfss_model(frames)
                        loss = criterion(logits, masks)

                    total_epoch_val_loss += loss.item()

                    # Get hard classes (0 or 1) for dice score calculation only
                    val_preds = torch.argmax(logits, dim=1, keepdim=True)
                    # Ensure mask has a channel dimension before one-hot encoding
                    mask_for_metric = masks if masks.ndim == 5 else masks.unsqueeze(1)
                    # One-hot encoding for MONAI's dice score calculation
                    val_preds_onehot = one_hot(val_preds, num_classes=config.decoder.num_classes)
                    masks_onehot = one_hot(mask_for_metric.long(), num_classes=config.decoder.num_classes)
                    val_dice_metric(y_pred=val_preds_onehot, y=masks_onehot)


            avg_val_loss = total_epoch_val_loss / len(val_dataloader)
            val_losses.append(avg_val_loss)

            avg_val_dice = val_dice_metric.aggregate().item()
            val_dice_scores.append(avg_val_dice)
            val_dice_metric.reset()

            epoch_duration = (time.time() - epoch_start_time) / 60  # in minutes
            logger.info(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Dice: {avg_val_dice:.4f} | Duration: {epoch_duration:.2f} min")

            # Update best model if the validation loss is the lowest so far
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                is_best = True
                epochs_no_improve = 0  # Reset counter for early stopping
                logger.info(f"! - New best validation loss: {best_val_loss:.4f} (2d Dice (not 3d): {avg_val_dice:.4f})")
            else:
                epochs_no_improve += 1
                logger.info(f"Early Stopping counter: {epochs_no_improve}/{early_stopping_patience}")

            # Check early stopping condition
            if epochs_no_improve >= early_stopping_patience:
                logger.info(f"Early stopping triggered! No improvement in the validation loss for {early_stopping_patience} epochs.")

                # Filters out frozen parameters (like frozen foundation models) but retains trainable parameters and BatchNorm buffers
                model_params = dict(vfss_model.named_parameters())
                storage_optimized_state_dict = {  # frozen foundation model weights are not part of this state dict anymore
                    k: v for k, v in vfss_model.state_dict().items()
                    if (k not in model_params) or (model_params[k].requires_grad)
                }
                checkpoint_data = {
                    "epoch": epoch + 1,  # saves epoch number where training should restart from
                    "model_state_dict": storage_optimized_state_dict,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "val_dices": val_dice_scores,
                    "best_val_loss": best_val_loss,
                    "epochs_no_improve": epochs_no_improve  # Save counter for early-stopping
                }
                # Overwrites checkpoint after every epoch with current state
                torch.save(checkpoint_data, latest_checkpoint_path)

                break  # Exit the training loop

        else:  # in this case no validation data, because of final_training=true
            epoch_duration = (time.time() - epoch_start_time) / 60  # in minutes
            logger.info(f"Train Loss: {avg_train_loss:.4f} | Duration: {epoch_duration:.2f} min")


        plot_training_progress(train_losses, val_losses, val_dice_scores, checkpoint_dir)

        # Additionally, save metrics to CSV file
        with open(metrics_csv_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            if avg_val_loss is not None:
                val_loss_str = f"{avg_val_loss}"
                val_dice_str = f"{avg_val_dice}"
            else:
                val_loss_str = ""
                val_dice_str = ""
            writer.writerow([epoch + 1, f"{avg_train_loss}", val_loss_str, val_dice_str, epoch_duration])


        # Filters out frozen parameters (like frozen foundation models) but retains trainable parameters and BatchNorm buffers
        model_params = dict(vfss_model.named_parameters())
        storage_optimized_state_dict = {  # frozen foundation model weights are not part of this state dict anymore
            k: v for k, v in vfss_model.state_dict().items()
            if (k not in model_params) or (model_params[k].requires_grad)
        }
        checkpoint_data = {
            "epoch": epoch + 1,  # saves epoch number where training should restart from
            "model_state_dict": storage_optimized_state_dict,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "val_dices": val_dice_scores,
            "best_val_loss": best_val_loss,
            "epochs_no_improve": epochs_no_improve  # Save counter for early-stopping
        }

        # Overwrites checkpoint after every epoch with current state
        torch.save(checkpoint_data, latest_checkpoint_path)

        # Overwrites the best checkpoint only if the validation loss is smaller than before
        if is_best:
            torch.save(checkpoint_data, best_checkpoint_path)

        # If final training=true, save the very last epoch additionally as best_checkpoint.pth for consistency
        if val_dataloader is None and (epoch + 1) == config.training.num_epochs:
            logger.info("Final training complete. Saving the final model as best_checkpoint.pth.")
            torch.save(checkpoint_data, best_checkpoint_path)

if __name__ == "__main__":
    main()