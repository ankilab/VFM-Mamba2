import torch
import torch.nn.functional as F
from segment_anything import sam_model_registry
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os


def extract_medsam_features(image_tensor: torch.Tensor, checkpoint_path: str = "medsam_vit_b.pth") -> torch.Tensor:
    """Extracts spatial feature maps from a medical image using the MedSAM image encoder.

    This function initializes the MedSAM architecture (based on ViT-B), resizes the
    input tensor to the expected 1024x1024 resolution, and passes it through the
    image encoder to obtain the spatial features.

    Args:
        image_tensor (torch.Tensor): The input image tensor of shape (B, C, H, W).
            Typically, C=3 (RGB format). For grayscale X-rays, the single channel should be repeated 3 times.
        checkpoint_path (str, optional): The file path to the MedSAM checkpoint. Defaults to "medsam_vit_b.pth".

    Returns:
        torch.Tensor: The extracted feature map tensor, typically of shape (B, 256, 64, 64).
    """
    # Define model type for MedSAM (it uses the standard ViT-B backbone)
    model_type = "vit_b"

    # Initialize the model and load MedSAM weights
    medsam_model = sam_model_registry[model_type](checkpoint=checkpoint_path)
    medsam_model.eval()

    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    medsam_model.to(device)
    image_tensor = image_tensor.to(device)

    # MedSAM expects 1024x1024 inputs.
    image_tensor = F.interpolate(image_tensor, size=(1024, 1024), mode="bilinear", align_corners=False)

    # Perform forward pass through the image encoder only
    with torch.no_grad():
        features = medsam_model.image_encoder(image_tensor)

    return features


def extract_dinov2_features(image_tensor: torch.Tensor, model_name: str = "dinov2_vitb14") -> torch.Tensor:
    """Extracts spatial feature maps from an image using a DINOv2 image encoder.

    DINOv2 uses a Vision Transformer (ViT) with patch size 14. The input is divided into 14x14 patches, so the
    spatial resolution of the output feature map depends on the input size. For a 518x518 input (= 37x37 patches),
    the output is (B, 37*37, embed_dim) which gets reshaped to (B, embed_dim, 37, 37).

    Args:
        image_tensor (torch.Tensor): Input image tensor of shape (B, C, H, W).
            For grayscale images, repeat the channel 3 times beforehand.
        model_name (str): Which DINOv2 variant to load via torch.hub.
            Options: "dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"
            Defaults to "dinov2_vitb14" (closest in size to MedSAM's ViT-B).

    Returns:
        torch.Tensor: Spatial feature map of shape (B, embed_dim, H_patches, W_patches).
            For dinov2_vitb14 with 518x518 input: (B, 768, 37, 37).
    """
    # Load pretrained DINOv2 from torch.hub (downloads automatically on first run)
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    image_tensor = image_tensor.to(device)

    # Input size must be divisible by patch_size (14).  Patch size is always 14 for DINOv2
    # 518 = 14 * 37 is the standard DINOv2 evaluation resolution.
    target_size = 266
    image_tensor = F.interpolate(image_tensor, size=(target_size, target_size), mode="bilinear", align_corners=False)

    # DINOv2 expects ImageNet-normalized inputs
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    image_tensor = (image_tensor - mean) / std

    with torch.no_grad():
        # get_intermediate_layers returns patch tokens (no [CLS] token)
        # Returns list of tensors of shape (B, num_patches, embed_dim)
        output = model.get_intermediate_layers(image_tensor, n=1)[0]

    # Reshape from (B, num_patches, embed_dim) -> (B, embed_dim, H_patches, W_patches)
    B, num_patches, embed_dim = output.shape
    H_patches = W_patches = int(num_patches ** 0.5)  # 37 for 518x518 input
    features = output.reshape(B, H_patches, W_patches, embed_dim).permute(0, 3, 1, 2)
    # Final shape: (B, 768, 37, 37) for vitb14

    return features


def extract_dinov3_features(image_tensor: torch.Tensor, weights_path: str) -> torch.Tensor:
    """Extracts spatial feature maps from an image using a DINOv3 image encoder.

    DINOv3 uses a Vision Transformer (ViT) with patch size 16. By keeping the native
    256x256 resolution, the output spatial grid directly matches 16x16. The function
    handles the ImageNet normalization and safely discards the CLS and register tokens.

    Args:
        image_tensor (torch.Tensor): Input image tensor of shape (B, C, H, W).
        weights_path (str): The absolute or relative path to the downloaded DINOv3 .pth weights.

    Returns:
        torch.Tensor: Spatial feature map of shape (B, 768, 16, 16).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Robust HPC Loading Strategy
    # try:
    model = torch.hub.load("facebookresearch/dinov3", "dinov3_vitb16", weights=str(weights_path))
    # except Exception:
    #     print("DINOv3: Internet connection failed. Loading from local repo '../dinov3_repo'")
    #     model = torch.hub.load(
    #         repo_or_dir="../dinov3_repo",  # TODO: also denke hier müsste ich dinov3 git repo clonen und in mein verzeichnis ablegen! ABER erstmal testen ob es mit obigen code auch direkt schon auf HPC läuft weil das wäre ja viel einfacher!
    #         model="dinov3_vitb16",
    #         source="local",
    #         weights=str(weights_path)
    #     )

    model.eval()
    model.to(device)
    image_tensor = image_tensor.to(device)

    # Maintain native 256x256 resolution (256 / 16 = 16x16 grid)
    image_tensor = F.interpolate(image_tensor, size=(256, 256), mode="bilinear", align_corners=False)

    # DINOv3 expects ImageNet-normalized inputs
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    image_tensor = (image_tensor - mean) / std

    with torch.no_grad():
        # get_intermediate_layers automatically handles stripping the CLS and register tokens
        output = model.get_intermediate_layers(image_tensor, n=1)[0]

    B_flat, num_patches, embed_dim = output.shape
    H_patches = W_patches = int(num_patches ** 0.5)

    # Reshape and permute into a standard spatial grid
    features = output.reshape(B_flat, H_patches, W_patches, embed_dim).permute(0, 3, 1, 2)
    return features


def visualize_features_pca(features: torch.Tensor) -> None:
    """Visualizes high-dimensional feature maps by reducing them to RGB via PCA.

    This function takes a feature tensor, flattens the spatial dimensions, applies PCA to reduce the channel dimension
    to 3, normalizes the values, and plots them as an RGB image.

    Args:
        features (torch.Tensor): The feature tensor of shape (B, C, H, W).
            Typically (1, 256, 64, 64) for MedSAM.
    """
    # Remove batch dimension, move to CPU, and convert to numpy
    # Shape changes from (1, 256, 64, 64) to (256, 64, 64)
    features_np = features.squeeze(0).cpu().numpy()

    c, h, w = features_np.shape

    # Reshape the array to (num_pixels, num_channels) -> (4096, 256)
    # Transpose so that each row is a pixel and each column is a feature
    features_flattened = features_np.reshape(c, h * w).T

    # Apply PCA to reduce the 256 dimensions down to 3 (for RGB visualization)
    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(features_flattened)

    # Normalize the 3 PCA components to a range of [0, 1] so matplotlib can plot them as colors
    # Normalize each component (column) independently
    pca_normalized = (pca_result - pca_result.min(axis=0)) / (pca_result.max(axis=0) - pca_result.min(axis=0))

    # Reshape back to the spatial grid -> (64, 64, 3)
    pca_image = pca_normalized.reshape(h, w, 3)

    # Plot the result
    plt.figure(figsize=(8, 8))
    plt.imshow(pca_image)
    plt.title("Spatial Features (PCA projected to RGB)")
    plt.axis("off")
    plt.show()


def plot_all_feature_maps(features: torch.Tensor) -> None:
    """Plots all 256 spatial feature maps in a 16x16 grid for MedSAM (different for DINOv2)

    Takes the high-dimensional feature tensor and visualizes each channel independently. This helps in identifying
    specific channels that might act as edge detectors or specific object segmenters (like a bolus).

    Args:
        features (torch.Tensor): The feature tensor extracted from the model.
            Expected shape is (1, 256, 64, 64). <- For MedSAM (different for DINOv2)
    """
    # Remove batch dimension, move to CPU, and convert to numpy array
    # Shape changes from (1, 256, 64, 64) to (256, 64, 64)
    features_np = features.squeeze(0).cpu().numpy()

    # Verify we actually have 256 channels for a 16x16 grid
    num_channels = features_np.shape[0]
    if num_channels != 256 and num_channels != 768:
        print(f"Expected 256 or 768 channels, got {num_channels}. Grid might be incomplete.")

    if num_channels == 256:
        # Create a 16x16 grid of subplots
        fig, axes = plt.subplots(nrows=16, ncols=16, figsize=(20, 20))
    elif num_channels == 768:
        fig, axes = plt.subplots(nrows=32, ncols=24, figsize=(32, 24))

    # Iterate over all 256 channels and plot them
    for i, ax in enumerate(axes.flat):
        if i < num_channels:
            # standard is 'viridis' colormap: makes high activations (yellow) pop out against low activations (dark purple)
            ax.imshow(features_np[i])

        # Remove axes for a cleaner look
        ax.axis('off')

    # Reduce spacing between plots
    # plt.subplots_adjust(wspace=0.05, hspace=0.05)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Input is just an image from dev dataset
    image_path = "3149.png"  # grayscale image
    # Bei 3149.png sieht man deutlich bei dem Plot wo alle 256 feature maps im 16x16 Grid gezeigt werden,
    # dass beim 3. Plot der Bolus gelb ist, also ist dort eine hohe Aktivierung. Es gibt später auch feature maps,
    # wo man den Bolus deutlich schwarz hervorgehoben sieht, hier ist also eine deutliche negative Aktivierung (
    # Hemmung).


    raw_image = Image.open(image_path).convert("RGB")
    tensor_transform = transforms.ToTensor()
    image_tensor_3d = tensor_transform(raw_image)
    # unsqueeze(0) adds a dimension at index 0, turning [C, H, W] into [1, C, H, W] to add the batch dimension
    input_tensor = image_tensor_3d.unsqueeze(0)

    import numpy as np

    # Convert PIL Image to a numpy array to get the overall max value (usually 255)
    print("Max raw_image:", np.max(raw_image))

    # Get the max value from the PyTorch tensor (usually 1.0 due to ToTensor scaling)
    print("Max image_tensor_3d:", image_tensor_3d.max().item())


    ###############   MedSAM   ###############
    print("#" * 30, "   MedSAM")
    medSAM_weights = "../../src/weights/foundation_models/MedSAM/medsam_vit_b.pth"
    if not os.path.exists(medSAM_weights):
        print(f"MedSAM weights not found at {medSAM_weights}")
    else:
        extracted_features_medSAM = extract_medsam_features(input_tensor, medSAM_weights)
        print(f"Original Input Shape: {input_tensor.shape}")  # Original: [1, 3, 256, 256]
        print(f"Extracted Feature Shape: {extracted_features_medSAM.shape}")  # Output features: [1, 256, 64, 64]

        visualize_features_pca(extracted_features_medSAM)
        plot_all_feature_maps(extracted_features_medSAM)


    ###############   DINOv2   ###############
    print("#" * 30, "   DINOv2")
    extracted_features_dinov2 = extract_dinov2_features(input_tensor)
    print(f"Original Input Shape: {input_tensor.shape}")  # Original: [1, 3, 256, 256]
    print(f"Extracted Feature Shape: {extracted_features_dinov2.shape}")  # Output features: [1, 768, 37, 37]

    visualize_features_pca(extracted_features_dinov2)
    plot_all_feature_maps(extracted_features_dinov2)


    ###############   DINOv3   ###############
    print("#" * 30, "   DINOv3")
    dinov3_weights = "../../src/weights/foundation_models/DINOv3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    if not os.path.exists(dinov3_weights):
        print(f"WARNUNG: DINOv3 weights not found at {dinov3_weights}")
    else:
        extracted_features_dinov3 = extract_dinov3_features(input_tensor, dinov3_weights)
        print(f"Original Input Shape: {input_tensor.shape}")  # Original: [1, 3, 256, 256]
        print(f"Extracted Feature Shape: {extracted_features_dinov3.shape}")  # Output features: [1, 768, 16, 16]

        visualize_features_pca(extracted_features_dinov3)
        plot_all_feature_maps(extracted_features_dinov3)