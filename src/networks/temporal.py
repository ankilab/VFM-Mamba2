"""
Temporal model for VFSS bolus segmentation using Mamba (State Space Models).

Applies Mamba blocks along the temporal dimension to model bolus movement across frames. Input features from
the foundation model are reshaped so that each spatial patch becomes an independent sequence over T frames,
processed in parallel by Mamba.

Input/Output shape: (B, D, T, H_feat, W_feat)
    B: batch size
    D: embedding dimension (e.g. 256 for MedSAM, 768 for DINOv2)
    T: number of frames (temporal dimension)
    H_feat, W_feat: spatial feature map size (e.g. 64x64 for MedSAM)

B*H*W is being combined to process all spatial patches in parallel:
    (B, D, T, H, W) -> (B*H*W, T, D) -> Mamba -> (B*H*W, T, D) -> (B, D, T, H, W)

"""


import torch
import torch.nn as nn
from omegaconf import DictConfig
from mamba_ssm import Mamba, Mamba2


class TemporalModel(nn.Module):
    """
    Temporal module using Mamba to model the bolus dynamics over time across video frames.

    Applies one or more Mamba blocks along the temporal dimension T. Each spatial patch position is treated as
    an independent sequence over time, allowing Mamba to learn how features at each location evolve across frames.

    Uses residual connections between stacked Mamba blocks to stabilize training.
    Can be used with 1D feature representations per frame (e.g., CLS tokens) or with 2D feature maps.

    Args:
        config (DictConfig): OmegaConf config object containing hyperparameters:
            config.mamba.d_state: Size of the hidden state h (memory capacity).
            config.mamba.d_conv: Local convolution window size before SSM.
            config.mamba.expand: Internal dimension expansion factor.
            config.mamba.num_blocks: Number of Mamba blocks stacked sequentially.
            config.mamba.use_bidirectional: Whether to apply bidirectional Mamba blocks. If true, the temporal sequence
                is processed both forwards and backwards, allowing early frames to incorporate context from the future.
            config.foundation_model.embedding_dim: Input/output channel dimension D.

    Raises:
        ValueError: If num_blocks is not positive.
        ValueError: If embedding_dim is not positive.
        ValueError: If Mamba version is not 1, 2, or 3.
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__()

        mamba_version = config.mamba.version
        d_model = config.foundation_model.embedding_dim
        d_state = config.mamba.d_state
        d_conv  = config.mamba.d_conv
        expand  = config.mamba.expand
        num_blocks = config.mamba.num_blocks
        self.use_bidirectional = config.mamba.use_bidirectional

        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive. Got: {num_blocks}")
        if d_model <= 0:
            raise ValueError(f"embedding_dim must be positive. Got: {d_model}")

        if mamba_version == 1:
            MambaClass = Mamba
        elif mamba_version == 2:
            MambaClass = Mamba2
        elif mamba_version == 3:
            raise NotImplementedError("Mamba3 is not implemented yet.")
        else:
            raise ValueError(f"Mamba version must be 1, 2, or 3. Got: {mamba_version}")

        # TODO add additional mamba block where I process the clip from end to start instead of from start to end, such that also the first frame has information from the future frames
        # Stack 'num_blocks' Mamba blocks with LayerNorm before each block
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            single_block = nn.Sequential(
                # LayerNorm creates d_model (e.g. 256) learnable parameters gamma (for scaling = weight) and beta
                # (for shifting = bias) to normalize each layer (normalizes across the last dimension D for each time step independently, not across the entire frame.) and therefore stabalizes the training
                nn.LayerNorm(d_model),  # LayerNorm because mamba is sequence-based
                MambaClass(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
            )
            self.blocks.append(single_block)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies temporal Mamba blocks to feature maps across all frames.

        Combines B*H*W to process all spatial patches in parallel as independent temporal sequences.
        Residual connections are applied after each Mamba block to stabilize training with multiple stacked blocks.

        Args:
            x: Feature map tensor of shape (B, D, T, H_feat, W_feat).

        Returns:
            Temporally enriched (through Mamba) feature map of shape (B, D, T, H_feat, W_feat).
        """
        B, D, T, H, W = x.shape

        # B*H*W trick: treat each spatial patch as an independent sequence over T
        # (B, D, T, H, W) -> (B, H, W, T, D) -> (B*H*W, T, D)
        x_seq = x.permute(0, 3, 4, 2, 1).contiguous()  # (B, H, W, T, D)
        x_seq = x_seq.view(B * H * W, T, D)  # (B*H*W, T, D)

        # Apply stacked Mamba blocks with residual connections
        # Advantage of residual connections: Allows model to do nothing, if it is optimal (the Mamba block would just learn zeros everywhere and therefore x_seq = x_seq + 0)
        # Should also help against vanishing gradient and should help Mamba to only learn temporal change, instead of also image features
        # for block in self.blocks:
        #     x_seq = x_seq + block(x_seq)  # residual: (B*H*W, T, D)

        # print(f"Mamba input shape: {x.shape}")
        # print(f"B={B}, D={D}, T={T}, H={H}, W={W}")
        # print(f"B*H*W={B * H * W}")
        # print(f"x_seq shape = {x_seq.shape}")

        # CUDA grid error fix (RuntimeError: Triton Error [CUDA]: invalid argument)
        # cuda kernel has a hard grid limit (max 65535 in Y-dim), ensure to stay below 65535 -> chunking the huge B_flat dimension. (https://docs.nvidia.com/cuda/cuda-c-programming-guide/: Maximum y- or z-dimension of a grid of thread blocks = 65535) (prints during training before chunking: B*H*W=65536)
        max_mamba_batch = 8192
        out_chunks = []

        for i in range(0, B * H * W, max_mamba_batch):  # Mamba always sees everything of the time dimension, so I only split on pixel dimension
            chunk = x_seq[i:i + max_mamba_batch]

            # Apply stacked Mamba blocks with residual connections for this chunk
            for block in self.blocks:
                chunk = chunk + block(chunk)

            out_chunks.append(chunk)

        # Recombine all processed chunks
        x_seq = torch.cat(out_chunks, dim=0)
        # x_seq = self.mambaBlockTest(x_seq)

        # Reshape back to (B, D, T, H, W)
        x_seq = x_seq.view(B, H, W, T, D)  # (B, H, W, T, D)
        x_out = x_seq.permute(0, 4, 3, 1, 2).contiguous()  # (B, D, T, H, W)

        return x_out
    # TODO Alternative 1: Use Shape: (B, TxHxW, D) as mamba input alternatively --> then it is spatiotemporal -> B is small (e.g. 16), bypassing CUDA limits and I instead have really long sequence TxHxW which is what mamba build for, but Mamba has to find out which Pixels are next to each other in the 1d flattened array.
    # TODO Alternative 2: Use patches -> e.g. from 64x64 MedSam use convolution to go to 8x8 and then use this for Mamba