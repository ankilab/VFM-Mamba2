"""
Temporal model for VFSS bolus segmentation using Mamba (State Space Models).

Input/Output shape: (B, D, T, H_feat, W_feat)
    B: batch size
    D: embedding dimension (e.g. 256 for MedSAM, 768 for DINOv2)
    T: number of frames (temporal dimension)
    H_feat, W_feat: spatial feature map size (e.g. 64x64 for MedSAM)


Only in case temporal_only:
Applies Mamba blocks along the temporal dimension to model bolus movement across frames. Input features from
the foundation model are reshaped so that each spatial patch becomes an independent sequence over T frames,
processed in parallel by Mamba.
B*H*W is being combined to process all spatial patches in parallel:
    (B, D, T, H, W) -> (B*H*W, T, D) -> Mamba -> (B*H*W, T, D) -> (B, D, T, H, W)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from mamba_ssm import Mamba, Mamba2
import math


class _MambaBlock(nn.Module):
    """
    A single pre-norm Mamba block with a residual connection: out = x + Mamba(LayerNorm(x)).

    The mamba_ssm Mamba/Mamba2 mixers do not normalize their input, so the LayerNorm here is required (this is the
    standard Mamba block layout: norm -> mixer (pure mamba) -> residual). If bidirectional=True, the sequence is additionally
    processed in reverse and both scan directions are summed, so each position can also use future context.

    Operates on sequences of shape (N, L, D).
    N: number of independent parallel sequences.
    L: sequence length Mamba scans over.
    D: dimension (e.g. 256 for MedSAM, 768 for DINOv2).
    N and L differ depending on the used Mamba strategy (temporal_only, spatio_temporal, patch_based).

    "The standard block is: LN -> MHA/MLP -> Add." [https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/block.py]
    """

    def __init__(self, MambaClass, d_model: int, d_state: int, d_conv: int, expand: int, bidirectional: bool) -> None:
        super().__init__()
        # LayerNorm creates d_model (e.g. 256) learnable parameters gamma (for scaling = weight) and beta
        # (for shifting = bias) to normalize each layer (normalizes across the last dimension D for each token
        # (which is a time step in strategy temporal_only) independently, not across the entire frame) and therefore stabalizes the training
        self.norm = nn.LayerNorm(d_model)
        self.bidirectional = bidirectional
        self.mamba_fwd = MambaClass(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        if bidirectional:
            self.mamba_bwd = MambaClass(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        out = self.mamba_fwd(normed)
        if self.bidirectional:
            # Processing the reversed sequence through Mamba, then flipping the result back and then both scan directions are merged
            out_bwd = self.mamba_bwd(torch.flip(normed, dims=[1]))
            out = out + torch.flip(out_bwd, dims=[1])

        # Advantage of residual connections: Allows model to do nothing, if it is optimal (the Mamba block would just learn zeros everywhere and therefore x_seq = x_seq + 0)
        # Residual through addition should therefore help Mamba to only learn temporal change (delta), instead of also the image features.
        return x + out  # residual


class TemporalModel(nn.Module):
    """
    Temporal module using Mamba to model the bolus dynamics over time across video frames.

    Supports three strategies (config.mamba.strategy):
    - "temporal_only": Each spatial patch position is treated as an independent sequence over time, allowing Mamba
                        to learn how features at each location evolve across frames (Mamba scans time only).
    - "spatio_temporal": The whole volume is flattened to one (T*H*W) sequence per clip (Mamba scans space + time).
    - "patch_based": The spatial grid is first downsampled into patch tokens (via a convolution), then a spatio-temporal
                        scan runs over the patches; the result is upsampled back and added as a residual.

    Each block is a pre-norm Mamba block with a residual (LayerNorm -> Mamba -> residual). If use_bidirectional is
    set, every block additionally scans the reversed sequence, so early frames can use future context too.

    Args:
        config (DictConfig): OmegaConf config object containing hyperparameters:
            config.mamba.strategy: One of "temporal_only", "spatio_temporal", "patch_based".
            config.mamba.d_state: Size of the hidden state h (memory capacity).
            config.mamba.d_conv: Local convolution window size before SSM.
            config.mamba.expand: Internal dimension expansion factor.
            config.mamba.num_blocks: Number of Mamba blocks stacked sequentially.
            config.mamba.use_bidirectional: Whether to additionally scan each sequence in reverse. If true, the temporal sequence
                is processed both forwards and backwards, allowing early frames to incorporate context from the future.
            config.mamba.patch_size: Only used in case of strategy "patch_based". Spatial downsampling factor for the patch tokens.
        d_model (int, passed in from VFSSModel): Input/output channel dimension D = the foundation model's native output dim.

    Raises:
        ValueError: If num_blocks is not positive.
        ValueError: If d_model is not positive.
        ValueError: If Mamba version is not 1, 2, or 3.
        ValueError: If strategy is not one of the three supported strategies.
    """

    def __init__(self, config: DictConfig, d_model: int, feature_map_size: tuple[int, int]) -> None:
        super().__init__()

        # d_model is the embedding_dim (256 for MedSAM)
        mamba_version = config.mamba.version
        d_state = config.mamba.d_state
        d_conv  = config.mamba.d_conv
        expand  = config.mamba.expand
        num_blocks = config.mamba.num_blocks
        self.use_bidirectional = config.mamba.use_bidirectional
        self.strategy = config.mamba.strategy
        # Downsampling factor for the spatial grid in the "patch_based" strategy (ignored by the other strategies)
        self.patch_size = config.mamba.patch_size
        self.use_positional_embedding = config.mamba.use_positional_embedding
        self.feature_map_size = feature_map_size  # (H_feat, W_feat) of the foundation-model output -> sizes the spatial position embedding

        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive. Got: {num_blocks}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive. Got: {d_model}")
        if self.strategy not in ("temporal_only", "spatio_temporal", "patch_based"):
            raise ValueError(f"strategy must be 'temporal_only', 'spatio_temporal', or 'patch_based'. Got: {self.strategy}")

        if mamba_version == 1:
            MambaClass = Mamba
        elif mamba_version == 2:
            MambaClass = Mamba2
        elif mamba_version == 3:
            raise NotImplementedError("Mamba3 is not implemented yet.")
        else:
            raise ValueError(f"Mamba version must be 1, 2, or 3. Got: {mamba_version}")


        # Stack 'num_blocks' Mamba blocks behind each other (each: LayerNorm -> Mamba (+ reverse scan if bidirectional) -> residual)
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            single_block = _MambaBlock(MambaClass, d_model, d_state, d_conv, expand, self.use_bidirectional)
            self.blocks.append(single_block)

        # Final normalization after the block stack (standard for pre-norm architectures)
        self.final_norm = nn.LayerNorm(d_model)

        # "patch_based": a per-frame conv that downsamples the spatial grid into patch tokens, so Mamba sees regions
        # instead of single pixels. The patch features are later upsampled back to the original spatial size in forward()
        if self.strategy == "patch_based":
            self.patch_projection = nn.Conv2d(d_model, d_model, kernel_size=self.patch_size, stride=self.patch_size)

        # Optional learnable spatial positional embedding: 1d-vector of length d_model per spatial position, added to
        # every frame (broadcasted over batch and time). Independent of the Time T -> works for any clip length
        # (both the sliding-window and the full-video inference). Skipped for temporal_only, because each temporal
        # neighbor stays its neighbor
        if self.use_positional_embedding and self.strategy in ("spatio_temporal", "patch_based"):
            if self.strategy == "patch_based":
                # 2d conv where kernel size = stride = patch_size -> output size:
                # e.g. 37 / 8 = ceil(4.625) = 5, because in forward 37x37 is replicated to 40x40 to use all information
                H_num_patches = math.ceil(self.feature_map_size[0] / self.patch_size)
                W_num_patches = math.ceil(self.feature_map_size[1] / self.patch_size)
            else:  # spatio_temporal
                H_num_patches, W_num_patches = self.feature_map_size
            # (1, D, H_num_patches, W_num_patches): one learned vector per spatial location, automatically broadcasted by PyTorch over batch (and time)
            self.spatial_positional_embedding = nn.Parameter(torch.zeros(1, d_model, H_num_patches, W_num_patches))
            nn.init.trunc_normal_(self.spatial_positional_embedding, std=0.02)  # weight initialization as in Vivim or dinov2


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the temporal Mamba blocks to the foundation model feature maps, according to self.strategy.

        Args:
            x: Feature map tensor of shape (B, D, T, H_feat, W_feat).

        Returns:
            Temporally enriched (through Mamba) feature map of shape (B, D, T, H_feat, W_feat).
        """
        B, D, T, H, W = x.shape

        if self.strategy == "temporal_only":
            # No position embeddings necessary, because temporal neighbors stay neighbors
            # B*H*W trick: treat each spatial position as an independent sequence over T frames
            # (B, D, T, H, W) -> (B, H, W, T, D) -> (B*H*W, T, D)
            x_seq = x.permute(0, 3, 4, 2, 1).contiguous()  # (B, H, W, T, D)
            x_seq = x_seq.view(B * H * W, T, D)  # (B*H*W, T, D)

            # print(f"Mamba input shape: {x.shape}")
            # print(f"B={B}, D={D}, T={T}, H={H}, W={W}")
            # print(f"B*H*W={B * H * W}")
            # print(f"x_seq shape = {x_seq.shape}")

            x_seq = self._run_blocks_chunked(x_seq)  # B*H*W is too large -> chunking over the batch dimension
            x_seq = self.final_norm(x_seq)

            # Reshape back to (B, D, T, H, W)
            x_seq = x_seq.view(B, H, W, T, D)  # (B, H, W, T, D)
            x_seq = x_seq.permute(0, 4, 3, 1, 2).contiguous()  # (B, D, T, H, W)
            return x_seq

        elif self.strategy == "spatio_temporal":
            # One long spatio-temporal sequence per clip: (B, T*H*W, D). B is small (e.g. 16), so no chunking is needed;

            # Mamba has to find out which Pixels are next to each other in the 1d flattened array. To help with that:
            # Spatial positional embedding before flattening: (1, D, H, W) -> (1, D, 1, H, W)
            # so it broadcasts over batch and time, giving every frame the same per-location position code.
            if self.use_positional_embedding:
                x = x + self.spatial_positional_embedding.unsqueeze(2)

            # (B, D, T, H, W) -> (B, T, H, W, D) -> (B, T*H*W, D)
            x_seq = x.permute(0, 2, 3, 4, 1).contiguous()
            x_seq = x_seq.view(B, T * H * W, D)

            x_seq = self._run_blocks(x_seq)
            x_seq = self.final_norm(x_seq)

            x_seq = x_seq.view(B, T, H, W, D)
            x_seq = x_seq.permute(0, 4, 1, 2, 3).contiguous()
            return x_seq

        elif self.strategy == "patch_based":
            # Mamba sees regions directly (e.g. 8x8 grid convolved to 1x1)
            # Downsample the spatial grid into patch tokens, run a spatio-temporal scan across the patches, upsample
            # back, and add it as a residual so the full-resolution detail is preserved.

            # (B, D, T, H, W) -> (B, T, D, H, W) -> (B*T, D, H, W)
            x_bt = x.permute(0, 2, 1, 3, 4).contiguous().view(B * T, D, H, W)  # (B*T, D, H, W)


            # Padding, only in the case that H or W are not divisible by patch_size, such that the full feature map is used
            # MedSAM's 64x64 for example does not need it, but DINOv2 37x37 needs it (37x37 -> 40x40 -> 40/8= 5x5 (patch_size=8)
            pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
            pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
            if pad_h > 0 or pad_w > 0:
                # pad is 4d in this case, therefore the 2 last dimensions of x_bt (which is Height and Width) are being padded,
                # only in the direction right and bottom  (pad W by (0, pad_w), pad H by (0, pad_h))
                # (pad_left, pad_right, pad_top, pad_bottom)
                x_bt = F.pad(x_bt, (0, pad_w, 0, pad_h), mode="replicate")


            # 2dConv projection: Treats B*T as the batch dimension to process frames independently and
            # projects spatial patches across all D channels
            patches = self.patch_projection(x_bt)  # (B*T, D, H_patch, W_patch)

            # Add the spatial positional embedding as in the Vision Mamba Paper: one learned vector
            # per patch token, (1, D, H_p, W_p), broadcasted over the B*T frames
            if self.use_positional_embedding:
                patches = patches + self.spatial_positional_embedding

            _, _, H_patch, W_patch = patches.shape
            # (B * T, D, H_patch, W_patch) -> (B, T, D, H_patch, W_patch) -> (B, T, H_patch, W_patch, D) -> (B, T * H_patch * W_patch, D)
            x_seq = patches.view(B, T, D, H_patch, W_patch).permute(0, 1, 3, 4, 2).contiguous().view(B, T * H_patch * W_patch, D)

            x_seq = self._run_blocks(x_seq)
            x_seq = self.final_norm(x_seq)

            # (B, T * H_patch * W_patch, D) -> (B, T, H_patch, W_patch, D) -> (B, T, D, H_patch, W_patch) -> (B * T, D, H_patch, W_patch)
            patches_out = x_seq.view(B, T, H_patch, W_patch, D).permute(0, 1, 4, 2, 3).contiguous().view(B * T, D, H_patch, W_patch)

            # Interpolate proportionally to the padded size (e.g., 40x40 instead of 37x37)
            up = F.interpolate(patches_out, size=(H + pad_h, W + pad_w), mode="bilinear", align_corners=False)  # (B*T, D, H, W)
            # Cropping away the padding on the right and bottom to get back to original (H, W)
            up = up[:, :, :H, :W]

            # Reshape back to the original format
            up = up.view(B, T, D, H, W).permute(0, 2, 1, 3, 4).contiguous()  # (B, D, T, H, W)
            return x + up  # up is basically the movement delta -> adding it to the original input to preserve the full resolution input details

        else:
            raise ValueError(f"Unknown strategy '{self.strategy}'. Expected 'temporal_only', 'spatio_temporal', or 'patch_based'.")


    def _run_blocks(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Runs all Mamba blocks on a sequence (N, L, D). Use when N is small (no Triton grid-limit risk).

        Args:
            x_seq: Sequence tensor of shape (N, L, D) - N sequences, scanned length L, feature dim D.

        Returns:
            Tensor of shape (N, L, D) after all Mamba blocks.
        """
        for block in self.blocks:
            x_seq = block(x_seq)
        return x_seq


    def _run_blocks_chunked(self, x_seq: torch.Tensor, max_mamba_batch: int = 8192) -> torch.Tensor:
        """
        Runs all Mamba blocks on (N, L, D), chunking over N to stay below 65535 to respect the Triton grid
        limit (max 65535 in Y-dim). (CUDA grid error fix (RuntimeError: Triton Error [CUDA]: invalid argument)
        The sequences are independent, so chunking changes nothing numerically.

        (https://docs.nvidia.com/cuda/cuda-c-programming-guide/: Maximum y- or z-dimension of a grid of thread blocks = 65535)
        (prints during training before chunking: B*H*W=65536)

        Args:
            x_seq: Sequence tensor of shape (N, L, D); here N = B*H*W and can exceed the Triton grid limit.
            max_mamba_batch: Maximum number of sequences processed per chunk to stay under the grid limit.

        Returns:
            Tensor of shape (N, L, D) after all Mamba blocks (identical to processing all N sequences at once).
        """
        out_chunks = []
        for i in range(0, x_seq.shape[0], max_mamba_batch):  # Mamba always sees everything of the time dimension, so it only splits on pixel dimension
            chunk = x_seq[i:i + max_mamba_batch]
            for block in self.blocks:
                chunk = block(chunk)
            out_chunks.append(chunk)
        # Recombine and return all processed chunks
        return torch.cat(out_chunks, dim=0)