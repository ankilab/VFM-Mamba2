import matplotlib.pyplot as plt
from pathlib import Path

def plot_training_progress(train_losses: list[float], val_losses: list[float], save_dir: Path) -> None:
    """
    Plots the training and validation loss over epochs and saves it as a PNG file.

    Overwrites the existing plot after every epoch to update the plot.

    Args:
        train_losses (list[float]): List of training losses per epoch.
        val_losses (list[float]): List of validation losses per epoch. Can be empty if final_training=True.
        save_dir (Path): Directory where the plot (training_progress.png) will be saved.
    """
    plt.figure(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, label="Train Loss", color="blue")

    # Plots the validation loss only if it exists
    if val_losses and len(val_losses) == len(train_losses):
        plt.plot(epochs, val_losses, label="Validation Loss", color="orange", linestyle="--")

    plt.title("Training and Validation Loss Progress")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)

    plt.xlim(1, max(2, len(train_losses)))  # max(2,..) such that the xlim never goes from 1 to 1

    # Remove top and right borders
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / "training_progress.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()