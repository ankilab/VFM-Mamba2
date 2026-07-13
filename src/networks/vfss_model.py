"""
This script combines the three modules:
    1. Foundation model (foundation.py)
    2. Temporal relationships via Mamba SSMs (temporal.py)
    3. Decoder (decoder.py)
"""

import torch
import torch.nn as nn
from omegaconf import DictConfig
from networks.foundation import FoundationModel
from networks.temporal import TemporalModel
from networks.decoder import Decoder

class VFSSModel(nn.Module):

    def __init__(self, config: DictConfig) -> None:
        """
        Initializes the full VFSS segmentation model.

        Combines foundation model encoder, temporal Mamba module, and the decoder into a single trainable network.

        Args:
            config: OmegaConf config object containing all model hyperparameters.
        """
        super().__init__()

        self.skip_connections = config.decoder.skip_connections

        self.foundation_model = FoundationModel(config)

        embedding_dim = self.foundation_model.embedding_dim  # e.g. 256 for MedSAM
        self.temporal_model = TemporalModel(config, embedding_dim, self.foundation_model.feature_map_size)
        self.decoder = Decoder(config, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Processes the input video clip through the entire network.

        Args:
            x: Raw input clip tensor of shape (B, T, H, W)

        Returns:
            Segmentation logits of shape (B, num_classes, T, H, W)
        """
        # Output Shape: (B, embedding_dim, T, 64, 64)
        foundation_features = self.foundation_model(x)

        temporal_features = self.temporal_model(foundation_features)

        logits = self.decoder(
            temporal_features=temporal_features,
            foundation_features=foundation_features if self.skip_connections.from_foundation_model else None,
            original_data=x if self.skip_connections.from_raw_image else None
        )

        return logits