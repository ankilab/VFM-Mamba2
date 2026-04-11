# Explanation about Dataset104_Bolus3D

This dataset is just  a copy of Dataset103_Bolus3D. Except for imagesTs and labelsTs, I did not copy those files as 
well, because I do not need them for training, but only for testing at the very and and I can just use the files, which
are already in the Dataset103_Bolus3D folder for that.

But this time, this dataset is used on the HPC TinyGPU A100 GPU to preprocess and train on the data.


## Disabling nnUNet Cropping (`crop_to_nonzero`) - Auto-crop off

As described in [Dataset105.md](../Dataset105_Bolus3D_256x256/Dataset105.md), the cropping has been turned off already 
for this Dataset104.

## Preprocessing
Preprocessing done directly on the TinyGPU A100 HPC Cluster GPU and created the folder
[Dataset104_Bolus3D](../../nnUNet_preprocessed/Dataset104_Bolus3D).

## All configurations - patch size depth z = [1...32]

Instead of creating one folder per dataset configuration, I keep reusing the same dataset Dataset104, but change the 
patch_size and batch_size as configurations in [nnUNetPlans.json](../../nnUNet_preprocessed/Dataset104_Bolus3D/nnUNetPlans.json).

The configurations 3d_fullres_z_depth1 till 3d_fullres_z_depth32 with the following patch_sizes are used:
- [1, 512, 512]
- [2, 512, 512]
- [4, 512, 512]
- [8, 512, 512]
- [16, 512, 512]
- [32, 512, 512]

The first number is the z-dimension, i.e. how many images are used in one patch during training. For example, 
the patch_size [8, 512, 512] means, that 8 successive 512x512 images are used from the stacked video.


**Plan**:
1. Try batch_size=16 & patch_size=[32,512,512] on 1 single A100 (40GB VRAM) GPU -> If CUDA out of memory, try 2. (-> As excepted I got an error: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 39.49 GiB of which 1.43 GiB is free. Including non-PyTorch memory, this process has 38.04 GiB memory in use. Of the allocated memory 37.54 GiB is allocated by PyTorch, and 18.99 MiB is reserved by PyTorch but unallocated.)
2. batch_size=16 & patch_size=[32,512,512] but on 4 x A100 GPUs
3. Another option would be to try to get access to Alex cluster with 80GB VRAM A100 GPU
4. If nothing works set batch_size to 8 or rescale (instead of crop) the images from 512x512 to 256x256


I also changed kernel_sizes and strides array in 
[nnUNetPlans.json](../../nnUNet_preprocessed/Dataset104_Bolus3D/nnUNetPlans.json)
in the configuration 3d_fullres_z_depth32 and the others -> had to add one each to the array because of 512x512
image size instead of 256x256 image size.


## nnUNet3d Training
I wrote the bash script [run_training.sh](../../nnUNet_preprocessed/Dataset104_Bolus3D/run_training.sh) for the HPC.
In there I did not use the --npz flag during nnunetv2 training for less memory and because it is only needed for
later ensembling, but I do not want to ensemble. Although, it might be interesting to let nnUNet find the best
ensemble of the different z_depth patch_size configurations. But it should be enough to tell the best z_depth by
looking at the dice scores of the validation set with the different configurations.
And the --npz flag is just additional computational / I/O workload, so better to not use it for now.

## FAILED
Training for Dataset104 did not work, even with using Multi GPU (4x A100 on the HPC) it lead 
to an error. Therefore, I created Dataset105, which is the same but the images and mask only
have a size of 256x256 now and not 512x512 anymore. Therefore, 4 times less memory footprint and even the batch_size 16 
and patch_size 32, 256, 256 does fit on a single A100 GPU (40GB).

See [Dataset105.md](../Dataset105_Bolus3D_256x256/Dataset105.md) for that.