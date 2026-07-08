# Configurations for different patch sizes in z-dimension

In Dataset105, I am using 256x256 sized images.


Added multiple configurations in [nnUNetPlans.json](nnUNetPlans_old.json):

## All configurations - patch size depth z = [1...32]

Instead of creating one folder per dataset configuration, I keep reusing the same dataset Dataset104, but change the 
patch_size and batch_size as configurations in [nnUNetPlans.json](../../nnUNet_preprocessed/Dataset104_Bolus3D/nnUNetPlans.json).

The configurations 3d_fullres_z_depth1 till 3d_fullres_z_depth32 with the following patch_sizes are used:
- [1, 256, 256]
- [2, 256, 256]
- [4, 256, 256]
- [8, 256, 256]
- [12, 256, 256]
- [16, 256, 256]
- [32, 256, 256]

The first number is the z-dimension, i.e. how many images are used in one patch during training. For example, 
the patch_size [8, 256, 256] means, that 8 successive 256x256 images are used from the stacked video.


Those configurations have been added to [nnUNetPlans.json](nnUNetPlans_old.json). They are called
3d_fullres_b16_p1, 3d_fullres_b16_p2, ..., 3d_fullres_b16_p32. This means I am using a batch
size of 16 and a patch size in z-dimension from 1 to 32 as described above.

In those configurations I changed these parameters:
- batch_size
- patch_size
- kernel_sizes
- strides

kernel_sizes had to be changed, because e.g. for a z-dimension of 1, it does not make sense 
to use a 3x3x3 kernel, since there is only one dimension in z and not 3.

strides had to be changed as well, because a stride of [2,2,2] means, that the image is halved 
in all dimensions, but if the patch_size in z-dimension is only 1, then this cannot be halved anymore 
and e.g. if z would be 4, then it can only be halved 2 times (4→2→1).


### Architectural Adjustments: Kernels and Strides

The `kernel_sizes` and `strides` must be carefully synchronized with the initial patch size in the Z-dimension to avoid mathematical impossibilities and to maximize the extraction of temporal features.

**The Stride Logic:**
In nnU-Net, a stride of `[2, 2, 2]` halves the feature maps in all three spatial dimensions. The Z-dimension can only be halved as long as it is an even number. For example, an initial patch size with Z=4 can be pooled exactly twice (4 -> 2 -> 1). Once the Z-dimension reaches 1, the stride for Z must strictly change to 1 (e.g., `[1, 2, 2]`). Attempting to pool a dimension of 1 would result in a mathematically invalid shape and crash the network.

**The Kernel Size Logic and Zero-Padding:**
To effectively learn temporal dynamics (the movement between frames), the network must process multiple frames simultaneously. Therefore, the temporal kernel size is kept at `3` (using a `[3, 3, 3]` kernel) for as long as possible. 

Crucially, even if the current feature map depth is only 2 frames, a `[3, 3, 3]` kernel is still applied. PyTorch handles this via zero-padding: it pads the temporal dimension with zeros, allowing the 3x3x3 kernel to convolve over the two frames and capture their relationship. The Z-kernel is only reduced to `1` (switching to a `[1, 3, 3]` kernel) in the exact stage where the pooling (strides) has reduced the temporal depth completely to 1. At this point, no temporal context is left to aggregate.
