import matplotlib.pyplot as plt
from pathlib import Path

def plot_training_progress(train_losses: list[float], val_losses: list[float], val_dices: list[float], save_dir: Path) -> None:
    """
    Plots the training and validation loss over epochs and saves it as a PNG and PDF file.
    Includes a secondary y-axis for the validation dice score.

    Overwrites the existing plot after every epoch to update the plot.

    Args:
        train_losses: List of training losses per epoch.
        val_losses: List of validation losses per epoch. Can be empty if final_training=True.
        val_dices: List of validation Dice scores per epoch.
        save_dir: Directory where the plots (training_progress.png and .pdf) will be saved.
    """
    # subplots to handle two y-axes
    fig, ax1 = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    # Loss plot on the left y-axis
    line1 = ax1.plot(epochs, train_losses, label="Train Loss", color="blue")[0]
    lines = [line1]

    plot_title = "Training Progress"
    # Plots the validation loss only if it exists
    if val_losses and len(val_losses) == len(train_losses):
        line2 = ax1.plot(epochs, val_losses, label="Validation Loss", color="orange", linestyle="--")[0]
        lines.append(line2)
        plot_title = "Training and Validation Progress"

    ax1.set_title(plot_title)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.set_xlim(1, max(2, len(train_losses)))  # max(2,..) such that the xlim never goes from 1 to 1

    # Remove top border for ax1
    ax1.spines["top"].set_visible(False)

    # Plots the dice score on the right y-axis
    if val_dices and len(val_dices) == len(train_losses):
        ax2 = ax1.twinx()  # Creates the second y-axis on the right
        line3 = ax2.plot(epochs, val_dices, label="Validation Dice", color="green", linestyle=":")[0]
        lines.append(line3)

        ax2.set_ylabel("Dice Score")
        ax2.set_ylim(0, 1.0)
        ax2.spines["top"].set_visible(False)
    else:
        # If no val_dice list with dice scores is provided, the right border is removed
        ax1.spines["right"].set_visible(False)

    # Combining legends from both axes into a single box
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right")

    save_dir.mkdir(parents=True, exist_ok=True)

    # Save as PNG
    png_path = save_dir / "training_progress.png"
    plt.savefig(png_path, bbox_inches="tight")

    # Save as PDF (vector graphics)
    pdf_path = save_dir / "training_progress.pdf"
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")

    plt.close()