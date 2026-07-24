"""
Decoder module for VFSS bolus segmentation.

This 2D Decoder operates on the feature maps of single frames. These feature maps are however, already, temporally
enriched through Mamba. This is why, no 3D decoder is necessary. Segmentation masks are reconstructed at the
original image resolution (256x256) for every frame in the clip.

Optionally uses skip connections from the foundation model features (before Mamba) and/or the raw input video to
preserve spatial details that may have been lost during temporal modeling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

def _create_conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """
    Creates a sequential block to convolve from in_channels to out_channels.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.

    Returns:
        Sequential block with two Conv2d layers each followed by BatchNorm2d and ReLU.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding="same"),
        nn.BatchNorm2d(out_channels),  # batchnorm because convolutional
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding="same"),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class Decoder(nn.Module):  # TODO: evtl. in Decoder2D umbenennen
    def __init__(self, config: DictConfig, embedding_dim) -> None:
        """
        Initialization for the 2D decoder to generate segmentation masks from Mamba features.

        Args:
            config: OmegaConf config object with foundation_model.embedding_dim,
                decoder.skip_connections.from_foundation_model,
                decoder.skip_connections.from_raw_image, and decoder.num_classes.
        """
        super().__init__()

        do_skip_connection_foundation_model = config.decoder.skip_connections.from_foundation_model
        do_skip_connection_raw_img = config.decoder.skip_connections.from_raw_image
        self.num_classes = config.decoder.num_classes

        # 1. Conv block:
        in_channels_conv1 = embedding_dim  # Mamba channel output is embedding_dim
        if do_skip_connection_foundation_model:
            # Two times as much channels, because the same foundation model size will be concatenated (without the temporal enrichment from Mamba)
            in_channels_conv1 *= 2

        self.conv1 = _create_conv_block(in_channels_conv1, 128)


        # 2. Conv block:
        in_channels_conv2 = 128  # Channel output of conv1
        if do_skip_connection_raw_img:
            # One extra channel for the raw image, which will be concatenated
            in_channels_conv2 += 1

        self.conv2 = _create_conv_block(in_channels_conv2, 64)

        # Final 1x1 convolution to produce class logits
        self.head = nn.Conv2d(64, self.num_classes, kernel_size=1)


    def forward(self, temporal_features: torch.Tensor, foundation_features: torch.Tensor | None = None,
                original_data: torch.Tensor | None = None) -> torch.Tensor:
        """
        Decodes Mamba features (and optional features from skip connections) into per-frame segmentation logits.

        Upsamples feature maps to 256x256 using bilinear interpolation + Conv2d to avoid checkerboard artifacts.
        Optionally fuses skip connections from the foundation model and/or raw input frames.
        Processes all T frames in parallel via the B*T trick.

        Args:
            temporal_features: Shape (B, D, T, H_feat, W_feat).
            foundation_features: Optional skip connection of shape (B, D, T, H_feat, W_feat).
            original_data: Optional raw frames of shape (B, T, H, W) for skip at 256x256.

        Returns:
            Segmentation logits of shape (B, num_classes, T, 256, 256).
        """

        B, D, T, H_feat, W_feat = temporal_features.shape  # Mamba output is the same as its input. The input is the output from the foundation model: [B, D, T, H_feat, W_feat], e.g. [16, 256, 32, 64, 64]

        # (B, D, T, H, W) -> (B, T, D, H, W)
        x = temporal_features.permute(0, 2, 1, 3, 4).contiguous()  # changes D with T
        # B*T trick: (B, T, D, H, W) -> (B*T, D, H, W)
        x = x.view(B * T, D, H_feat, W_feat)

        # Skip connection from the foundation model feature maps (same H_feat*W_feat size as after Mamba, therefore no change necessary and works equally for 64x64 MedSAM or 37x37 DINO)
        if foundation_features is not None:
            skip_fm = foundation_features.permute(0, 2, 1, 3, 4).contiguous()
            skip_fm = skip_fm.view(B * T, D, H_feat, W_feat)
            # Concatenating to allow the convolution to choose how much information comes from temporal frames vs. from direct foundation feature maps
            x = torch.cat([x, skip_fm], dim=1)  # (B*T, 2*D, H_feat, W_feat)

        # title = {Deconvolution and Checkerboard Artifacts}, author = {Odena, Augustus and Dumoulin, Vincent and Olah, Chris}:
        # https://distill.pub/2016/deconv-checkerboard/ -> Upsamling + Convolution is better than Transposed Convolution
        # That means, bilinear interpolation first e.g. from 64x64 to 128x128 and then learnable convolution to e.g. smooth edges
        # First upsampling to 128x128, no matter which input size. Therefore, it works for MedSAM's 64x64, but also with DINOv2 37x37
        x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        x = self.conv1(x)

        # Second upsamling to 256x256
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)

        # Skip connection from the original raw image (which has size 256x256)
        if original_data is not None:
            _, _, H_orig, W_orig = original_data.shape
            skip_raw = original_data.view(B * T, 1, H_orig, W_orig)  # only 1 channel for the 1 original greyscale image

            # Only if the original image has not the size of 256x256
            if H_orig != 256 or W_orig != 256:
                skip_raw = F.interpolate(skip_raw, size=(256, 256), mode="bilinear", align_corners=False)

            x = torch.cat([x, skip_raw], dim=1)  # (B*T, 129, 256, 256)

        x = self.conv2(x)
        x = self.head(x)  # (B*T, num_classes, 256, 256)

        # Undo B*T trick: (B*T, num_classes, 256, 256) -> (B, T, num_classes, 256, 256)
        x = x.view(B, T, self.num_classes, 256, 256)
        # Convert back to clip format: (B, num_classes, T, 256, 256)
        x = x.permute(0, 2, 1, 3, 4).contiguous()

        return x