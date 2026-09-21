"""
Foundation model module for VFSS bolus segmentation.

Provides a unified interface for different foundation model image encoders.
Processes full video clips by flattening the temporal dimension into the batch dimension (B*T),
passing all frames through the backbone in parallel, and reshaping back to clip format.


All encoders return tensors of shape (B, embedding_dim, T, H_feat, W_feat). The spatial feature-map size depends on the
encoder and configured input size: 64x64 for MedSAM and SAM, (input_size // 14)x(input_size // 14) for DINOv2, and
(input_size // 16)x(input_size // 16) for DINOv3.

Supported models (set via config.foundation_model.name):
    - MedSAM: SAM ViT-B fine-tuned on medical images
    - SAM: Original SAM ViT-B weights
    - DINOv2: Facebook DINOv2 ViT-B/14
    - DINOv3: Facebook DINOv3 ViT-B/16
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from omegaconf import DictConfig
from segment_anything import sam_model_registry


class FoundationModel(nn.Module):
    """
    Unified foundation model wrapper that processes full video clips.

    Flattens the temporal dimension into the batch dimension (B*T trick) to process all frames in parallel through
    the backbone, then reshapes back to clip format. The backbone is frozen if config.foundation_model.frozen=True.

    Args:
        config: OmegaConf config object. Uses:
            config.foundation_model.name: One of "MedSAM", "SAM", "DINOv2", "DINOv3".
            config.foundation_model.frozen: Whether to freeze backbone weights.

    Raises:
        ValueError: If config.foundation_model.name is not supported.
        FileNotFoundError: If the weight file does not exist.
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__()

        encoders = {
            "MedSAM": MedSAMEncoder,
            "SAM": SAMEncoder,
            "DINOv2": DINOv2Encoder,
            "DINOv3": DINOv3Encoder,
        }

        weight_paths = {
            "MedSAM": Path("../weights/foundation_models/MedSAM/medsam_vit_b.pth"),
            "SAM": Path("../weights/foundation_models/SAM/sam_vit_b_01ec64.pth"),
            "DINOv2": Path("../weights/foundation_models/DINOv2/dinov2_vitb14.pth"),
            "DINOv3": Path("../weights/foundation_models/DINOv3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
        }

        name = config.foundation_model.name
        frozen = config.foundation_model.frozen

        if name not in encoders:
            raise ValueError(f"Unknown foundation model '{name}'. Supported models: {list(encoders.keys())}")

        base_dir = Path(__file__).resolve().parent
        path_to_weights = base_dir / weight_paths[name]

        if not path_to_weights.exists():
            raise FileNotFoundError(f"Weights for '{name}' not found at {path_to_weights}")

        input_size = config.foundation_model.get("input_size", 256)  # only relevant for DINOv2 and DINOv3, because (Med)SAM needs to have 1024 input resolution

        if name in ["SAM", "MedSAM"]:
            self.encoder = encoders[name](path_to_weights, frozen)
        else:  # DINO foundation models get image inpute_size parameter
            self.encoder = encoders[name](path_to_weights, frozen, input_size)

        # Native output channel dimension of the chosen foundation model, which is read by the temporal model and
        # the decoder so they can adapt to the foundation model output shape (e.g. 256 for MedSAM/SAM, 768 for DINOv2/DINOv3).
        self.embedding_dim = self.encoder.embedding_dim
        # Spatial feature map size (H_feat, W_feat) of the chosen encoder, which is used by the temporal model to size the
        # (optional) learnable spatial positional embedding.
        self.feature_map_size = self.encoder.feature_map_size


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts features from a full video clip.

        Flattens temporal dimension into batch, runs encoder, reshapes back.

        Args:
            x: Grayscale clip tensor of shape (B, T, H, W).

        Returns:
            Feature map of shape (B, embedding_dim, T, H_feat, W_feat). H_feat=W_feat depends on the foundation
                model (64 for MedSAM/SAM, 37 for DINOv2, 16 for DINOv3).
        """
        B, T, H, W = x.shape

        # Add channel dim and flatten T into batch: (B, T, H, W) -> (B*T, 1, H, W)
        x_flat = x.view(B * T, 1, H, W)

        # Process in chunks to avoid OOM on large clips
        chunk_size = 16
        chunks = torch.split(x_flat, chunk_size, dim=0)

        features_chunks = []
        for i, chunk in enumerate(chunks):
            encoded_chunk = self.encoder(chunk)
            features_chunks.append(encoded_chunk)

        features_flat = torch.cat(features_chunks, dim=0)  # (B*T, D, 64, 64)

        # Reshape back to clip format: (B*T, D, 64, 64) -> (B, D, T, 64, 64)
        _, D, H_feat, W_feat = features_flat.shape
        features = features_flat.view(B, T, D, H_feat, W_feat)
        features = features.permute(0, 2, 1, 3, 4)  # permute to change from (B, T, D, H, W) to (B, D, T, H, W)

        return features  # (B, D, T, H_feat, W_feat)


class MedSAMEncoder(nn.Module):
    """
    SAM ViT-B image encoder with MedSAM weights.

    Accepts grayscale input, repeats channel to RGB, resizes to 1024x1024, and extracts spatial features via the
    SAM image encoder. Native output dimension: 256 channels at 64x64 spatial resolution.

    Args:
        path_to_weights: Path to medsam_vit_b.pth.
    """
    def __init__(self, path_to_weights: Path, frozen: bool) -> None:
        super().__init__()
        medsam = sam_model_registry["vit_b"](checkpoint=str(path_to_weights))
        self.backbone = medsam.image_encoder
        self.embedding_dim = 256  # SAM image-encoder output channels
        self.feature_map_size = (64, 64)  # MedSAM feature map output size
        self.frozen = frozen

        # Do not train foundation model backbone -> freeze it
        if self.frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts features from a batch of grayscale frames.

        Args:
            x: Grayscale tensor of shape (B*T, 1, H, W).

        Returns:
            Feature map of shape (B*T, embedding_dim, 64, 64).
        """
        x = x.repeat(1, 3, 1, 1)  # add RGB channels
        x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)

        # MedSAM was pretrained on [0, 1]-normalized images, so the [0, 1] input from dataset.py needs no further
        # normalization here (unlike SAM / DINOv2 / DINOv3, which expect ImageNet mean/std).

        # no_grad wraps only the backbone.
        if self.frozen:
            self.backbone.eval()
            with torch.no_grad():
                features = self.backbone(x)
        else:
            features = self.backbone(x)

        return features  # native 256-channel feature map


class SAMEncoder(nn.Module):
    """SAM ViT-B image encoder with original SAM weights.

    Identical architecture to MedSAMEncoder but initialized with original SAM weights instead of MedSAM fine-tuned weights.

    Args:
        path_to_weights: Path to sam_vit_b weights file.
    """

    # SAM was pretrained with ImageNet normalization.
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __init__(self, path_to_weights: Path, frozen: bool) -> None:
        super().__init__()
        sam = sam_model_registry["vit_b"](checkpoint=str(path_to_weights))
        self.backbone = sam.image_encoder
        self.embedding_dim = 256  # SAM image-encoder output channels
        self.feature_map_size = (64, 64)  # SAM feature map output size
        self.frozen = frozen

        if self.frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts features from a batch of grayscale frames.

        Args:
            x: Grayscale tensor of shape (B*T, 1, H, W).

        Returns:
            Feature map of shape (B*T, embedding_dim, 64, 64).
        """
        x = x.repeat(1, 3, 1, 1)  # add RGB channels
        x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)


        # SAM expects ImageNet-normalized inputs (input x is in [0, 1] from dataset.py)
        device = x.device
        mean = torch.tensor(self.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std  = torch.tensor(self.IMAGENET_STD,  device=device).view(1, 3, 1, 1)
        x = (x - mean) / std


        if self.frozen:
            self.backbone.eval()
            with torch.no_grad():
                features = self.backbone(x)
        else:
            features = self.backbone(x)

        return features  # native 256-channel feature map


class DINOv2Encoder(nn.Module):
    """
    DINOv2 ViT-B/14 image encoder.

    Resizes the input to the configured spatial size, applies ImageNet normalization, extracts patch tokens via
    get_intermediate_layers, and reshapes them into a spatial feature map. The output contains 768 channels and a spatial
    grid of size (input_size // 14)x(input_size // 14).

    Args:
        path_to_weights: Path to locally saved dinov2_vitb14.pth weights.
    """
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __init__(self, path_to_weights: Path, frozen: bool, input_size: int) -> None:
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        self.backbone.load_state_dict(torch.load(path_to_weights, map_location="cpu"))
        self.embedding_dim = self.backbone.embed_dim  # DINOv2 embedding dimension (e.g. 768 for ViT-B)
        self.feature_map_size = (input_size // 14, input_size // 14)  # e.g. (19, 19) patch grid for 266x266 input and patch size 14 (266/14 = 19)
        self.frozen = frozen
        self.input_size = input_size

        if self.frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts DINOv2 patch features from a batch of grayscale frames.

        Args:
            x: Grayscale tensor of shape (B*T, 1, H, W).

        Returns:
            Feature map of shape (B*T, 768, 37, 37).
        """
        x = x.repeat(1, 3, 1, 1)  # add RGB channels
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)

        device = x.device
        mean = torch.tensor(self.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std  = torch.tensor(self.IMAGENET_STD,  device=device).view(1, 3, 1, 1)
        # DINOv2 expects ImageNet-normalized inputs
        x = (x - mean) / std

        # Extract the full patch tokens (not the CLS token) so the decoder gets a full spatial feature map.
        # get_intermediate_layers returns the patch tokens of the last block: (B, num_patches, 768).
        if self.frozen:
            self.backbone.eval()
            with torch.no_grad():
                output = self.backbone.get_intermediate_layers(x, n=1)[0]
        else:
            output = self.backbone.get_intermediate_layers(x, n=1)[0]

        # Reshape (B, num_patches, 768) -> (B, 768, H_patches, W_patches). For 266x266 input and patch size 14,
        # the patch grid is 19x19.
        B_flat, num_patches, embed_dim = output.shape
        H_patches = W_patches = int(num_patches ** 0.5)
        features = output.reshape(B_flat, H_patches, W_patches, embed_dim).permute(0, 3, 1, 2)

        # Returns the native 19x19 patch grid directly
        return features  # (B*T, 768, 19, 19)


class DINOv3Encoder(nn.Module):
    """
    DINOv3 ViT-B/16 image encoder.

    Mirrors DINOv2Encoder: resizes the input, applies ImageNet normalization, and extracts the full patch tokens.
    DINOv3 uses the same ImageNet mean/std as DINOv2.

    NOTE: the entrypoint ("dinov3_vitb16"), the `embed_dim` attribute and the `get_intermediate_layers` API were
    verified against facebookresearch/dinov3, but this has not been run end-to-end yet. Practical prerequisites:
    the DINOv3 weights are gated (accept the license, download the .pth, place it at the configured path), and
    torch.hub needs the DINOv3 repo code (internet or a local clone).

    Args:
        path_to_weights: Path to the locally saved DINOv3 ViT-B/16 weights.
    """
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __init__(self, path_to_weights: Path, frozen: bool, input_size: int) -> None:
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov3", "dinov3_vitb16", weights=str(path_to_weights))
        self.embedding_dim = self.backbone.embed_dim  # native DINOv3 ViT embedding dim (e.g. 768 for ViT-B)
        self.feature_map_size = (input_size // 16, input_size // 16)  # e.g. (16, 16) patch grid for 256x256 input and patch size 16 (256/16 = 16)
        self.frozen = frozen
        self.input_size = input_size

        if self.frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts DINOv3 features from a batch of grayscale frames.

        Args:
            x: Grayscale tensor of shape (B*T, 1, H, W), values in [0, 1].

        Returns:
            Feature map of shape (B*T, 768, 16, 16).
        """
        x = x.repeat(1, 3, 1, 1)  # add RGB channels
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)

        # DINOv3 expects ImageNet-normalized inputs (input x is in [0, 1] from dataset.py)
        device = x.device
        mean = torch.tensor(self.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std  = torch.tensor(self.IMAGENET_STD,  device=device).view(1, 3, 1, 1)
        x = (x - mean) / std

        # Extract the full patch tokens (NOT the CLS token), mirroring DINOv2, so the decoder gets a spatial map.
        if self.frozen:
            self.backbone.eval()
            with torch.no_grad():
                # get_intermediate_layers automatically handles stripping the CLS and register tokens
                # shape of output is torch.Size([16, 256, 768]), so 256 because 261 - cls_token - 4 register token (trash token) = 256
                output = self.backbone.get_intermediate_layers(x, n=1)[0]
        else:
            output = self.backbone.get_intermediate_layers(x, n=1)[0]

        # Reshape (B, num_patches, 768) -> (B, 768, H_patches, W_patches). For 256x256 input and patch size 16,
        # the patch grid is 16x16.
        B_flat, num_patches, embed_dim = output.shape
        H_patches = W_patches = int(num_patches ** 0.5)
        features = output.reshape(B_flat, H_patches, W_patches, embed_dim).permute(0, 3, 1, 2)

        # Return the native 16x16 patch grid directly; the decoder upsamples to 256 anyway.
        return features  # (B*T, 768, 16, 16)  # if chunking is activated the first shape is chunk_size instead of B*T


