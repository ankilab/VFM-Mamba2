# Dataset105

This dataset is equivalent to [Dataset104_Bolus3D](../Dataset104_Bolus3D) but uses
image and mask size of 256x256 instead of 512x512.

Therefore, the [corrected_dataset_raw_256x256](../../../../../Datasets/corrected_dataset_raw_256x256)
folder has been created via the script [rescale_images_to_256x256.py](../../../../../Datasets/corrected_dataset_raw_256x256/rescale_images_to_256x256.py).

The script [prepare_nnUNet_dataset.py](../../prepare_nnUNet_dataset.py) has been used
to create the nnUNet_raw/Dataset105_Bolus3D_256x256 data. I did not create a 2D nnUNet 
dataset for [nnUNet_raw](../../../../frame-by-frame%20models/nnUNet2d/nnUNet_raw), but 
only a nnUNet 3D dataset <Dataset105_Bolus3D_256x256>, because training with a patch_size
of 1 in the z-dimension, should be equivalent to train the 2d nnUNet.

## Different configurations during training

Training is done multiple times with different patch_sizes:
- [1, 256, 256]
- [2, 256, 256]
- [4, 256, 256]
- [8, 256, 256]
- [12, 256, 256]
- [16, 256, 256]
- [32, 256, 256]

This is explained in detail in [nnUNetPlans Configurations for different patch sizes.md](../../nnUNet_preprocessed/Dataset105_Bolus3D_256x256/nnUNetPlans%20Configurations%20for%20different%20patch%20sizes.md).

## Training different configs with Dataset105

### Training the different patch_size configurations
To train the different patch_size configurations the batch script 
[run_training_array.sh](../../nnUNet_results/wrong_data_augmentation_Dataset105_Bolus3D_256x256/bash_script_and_logs/run_training_array.sh)
is an array batch script, which performs a 1D Grid search over the different patch_sizes (in z-dimension) as described 
by the configs.

The array has a length of 30 to train the 6 configurations * 5 folds per configuration.

Additionally, the batch script can just be run again after all 30 array jobs have been done and will automatically 
resume only the nnUnet trainings, which are not finished yet to get to 1000 epochs for all configurations and folds.


### Venv change to use editable installation instead of nnunet directly
```bash
conda activate dl_env_nnunet

# Uninstall the standard pip version of nnunetv2
pip uninstall nnunetv2

cd "master_thesis/Baseline\ models/temporal\ models/nnUNet3d/nnUNet_source_code/"
# Install editable installation
pip install -e .
```

## Modifications to the original code

Changes are identical to the changes that have been made to the original nnunetv2 code, as can be seen in 
[Dataset105.md](../nnUNet3d/nnUNet_raw/Dataset105_Bolus3D_256x256/Dataset105.md).

- Adjustments were made to the data augmentation strategies to align with the requirements of the VFSS videos
   via a custom trainer 
    [nnUNetTrainer_VFSS.py](../../nnUNet_source_code/nnunetv2/training/nnUNetTrainer/variants/nnUNetTrainer_VFSS.py).
- The function `crop_to_nonzero` in ``nnunetv2/preprocessing/cropping/cropping.py`` was replaced 
  with a bypass that returns the original data without cropping.



# Appendix (Old training with wrong data augmentation)
nnUNet has been trained with using the nnUNet framework directly using ``pip install nnunetv2``.
Version nnunetv2 2.6.4.

The new training with the corrected data augmentation via a custom trainer is trained via editable
installation of nnUNet: 'pip install -e' and the explanation can be found above this appendix section.

This section describes how nnUNet has been modified for training before the correction of the data augmentation.
Therefore, this section is not relevant anymore. The result of this training is saved here:
[wrong_data_augmentation_Dataset105_Bolus3D_256x256](../../nnUNet_results/wrong_data_augmentation_Dataset105_Bolus3D_256x256)



## nnUNet Changes:
To make the training work with those specific patch_sizes and to turn off auto-crop the following describes how this has
been done.

### Disabling nnUNet Cropping (`crop_to_nonzero`) - Auto-crop off

For this and following HPC runs, the default nnUNet cropping mechanism was manually disabled. 

**Reason:**
An analysis of the `dataset_fingerprint.json` from previous baseline runs (Dataset 103) revealed a `median_relative_size_after_cropping` of ~0.97. Since only about 12 pixels were cropped at the borders, the performance gain during training is negligible. Disabling it avoids the unnecessary overhead of padding the predictions back to their original size during inference.

**Implementation:**
Since nnUNetv2 does not provide a command-line flag to disable cropping, the source code inside the isolated conda environment (`dl_env_nnunet`) on the HPC cluster was modified directly.

File modified (only on the HPC): 
`$WORK/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/preprocessing/cropping/cropping.py`

(Also changed locally `C:\Users\nick-\AppData\Local\Programs\Python\Python310\Lib\site-packages\nnunetv2\preprocessing\cropping\cropping.py`)


The function `crop_to_nonzero` was replaced with a bypass that returns the original data and a full-size bounding box:

```python
def crop_to_nonzero(data, seg=None, nonzero_label=-1):
    """
    Bypasses the cropping process to avoid unnecessary padding.
    Returns the original data, original segmentation, and a full-size bounding box.
    """
    bbox = [[0, data.shape[i]] for i in range(1, len(data.shape))]
    return data, seg, bbox
```

This successfully worked as can be seen in [dataset_fingerprint.json](../../nnUNet_preprocessed/Dataset105_Bolus3D_256x256/dataset_fingerprint.json)
and [nnUNetPlans.json](../../nnUNet_preprocessed/Dataset105_Bolus3D_256x256/nnUNetPlans%20old.json), because the image sizes
now stay at 256x256.


**Data Augmentation Patch: `replicate` vs. `reflect` mode Padding**

nnU-Net's 3D Gaussian blur requires border padding, which causes an error for very thin patch depths (`Z=1`, `Z=2`).

- `reflect` fails: PyTorch requires padding size < input dimension - impossible when padding up to 3 voxels with depth 1 or 2.  (`[A, B, C]` → `[C, B, A, B, C, B, A]`)
- `replicate` works: Duplicates the border pixel (`[A, B, C]` → `[A, A, A, B, C, C, C]`) with no minimum depth requirement, resolving the crash while keeping augmentation consistent.


To change the mode, I changed the code in:

`$WORK/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py`

(Also changed locally `C:\Users\nick-\AppData\Local\Programs\Python\Python310\Lib\site-packages\batchgeneratorsv2\transforms\noise\gaussian_blur.py`)

Changed from

```python
# In the original code this was line 63
img_padded = pad(img, padding, mode="reflect")
```
to
```python
img_padded = pad(img, padding, mode="replicate")
```

This change was necessary, because when still using mode="reflect", the following error occurred during the training run of patch_size=[1,256,256] (=p01):
```
Copying preprocessed data to /tmp/1566427.tinygpu...
======================================================
Start training for config: 3d_fullres_b16_p1 --- Fold: 0
Job ID: 1566427 --- Array Task ID: 0
======================================================
Status: No previous training found. Starting fresh...

############################
INFO: You are using the old nnU-Net default plans. We have updated our recommendations. Please consider using those instead! Read more here: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md
############################

Using device: cuda:0

#######################################################################
Please cite the following paper when using nnU-Net:
Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature methods, 18(2), 203-211.
#######################################################################

2026-04-06 20:33:06.887914: Using torch.compile...
2026-04-06 20:33:07.873535: do_dummy_2d_data_aug: True
2026-04-06 20:33:07.874567: Using splits from existing split file: /tmp/1566427.tinygpu/nnUNet_preprocessed/Dataset105_Bolus3D_256x256/splits_final.json
2026-04-06 20:33:07.875216: The split file contains 5 splits.
2026-04-06 20:33:07.875726: Desired fold for training: 0
2026-04-06 20:33:07.876176: This split has 109 training and 24 validation cases.
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (1, 1) at dimension 1 of input [1, 1, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 1, 256, 256]
Exception in background worker 5:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (1, 1) at dimension 1 of input [1, 1, 256, 256]
Exception in background worker 1:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 1, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (3, 3) at dimension 1 of input [1, 1, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 1, 256, 256]
Exception in background worker 0:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (3, 3) at dimension 1 of input [1, 1, 256, 256]
Exception in background worker 6:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 1, 256, 256]
using pin_memory on device 0
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/bin/nnUNetv2_train", line 6, in <module>
    sys.exit(run_training_entry())
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/run/run_training.py", line 266, in run_training_entry
    run_training(args.dataset_name_or_id, args.configuration, args.fold, args.tr, args.p, args.pretrained_weights,
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/run/run_training.py", line 207, in run_training
    nnunet_trainer.run_training()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py", line 1367, in run_training
    self.on_train_start()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py", line 900, in on_train_start
    self.dataloader_train, self.dataloader_val = self.get_dataloaders()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py", line 690, in get_dataloaders
    _ = next(mt_gen_train)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 196, in __next__
    item = self.__get_next_item()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 181, in __get_next_item
    raise RuntimeError("One or more background workers are no longer alive. Exiting. Please check the "
RuntimeError: One or more background workers are no longer alive. Exiting. Please check the print statements above for the actual error message
```

And this was the error during training with patch_size=[2,256,256] (=p02):
```
Copying preprocessed data to /tmp/1566428.tinygpu...
======================================================
Start training for config: 3d_fullres_b16_p2 --- Fold: 0
Job ID: 1566428 --- Array Task ID: 1
======================================================
Status: No previous training found. Starting fresh...

############################
INFO: You are using the old nnU-Net default plans. We have updated our recommendations. Please consider using those instead! Read more here: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md
############################

Using device: cuda:0

#######################################################################
Please cite the following paper when using nnU-Net:
Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature methods, 18(2), 203-211.
#######################################################################

2026-04-06 20:33:24.554029: Using torch.compile...
2026-04-06 20:33:25.501165: do_dummy_2d_data_aug: True
2026-04-06 20:33:25.502214: Using splits from existing split file: /tmp/1566428.tinygpu/nnUNet_preprocessed/Dataset105_Bolus3D_256x256/splits_final.json
2026-04-06 20:33:25.503058: The split file contains 5 splits.
2026-04-06 20:33:25.503588: Desired fold for training: 0
2026-04-06 20:33:25.504085: This split has 109 training and 24 validation cases.
using pin_memory on device 0
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Exception in background worker 4:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Exception in background worker 0:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Exception in background worker 5:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Exception in background worker 1:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (3, 3) at dimension 1 of input [1, 2, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Exception in background worker 7:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (3, 3) at dimension 1 of input [1, 2, 256, 256]
Exception in background worker 2:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 53, in producer
    item = next(data_loader)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/data_loader.py", line 126, in __next__
    return self.generate_train_batch()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/dataloading/data_loader.py", line 207, in generate_train_batch
    tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/compose.py", line 13, in apply
    data_dict = t(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/utils/random.py", line 20, in apply
    return self.transform(**data_dict)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 18, in __call__
    return self.apply(data_dict, **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/base/basic_transform.py", line 65, in apply
    data_dict['image'] = self._apply_to_image(data_dict['image'], **params)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 140, in _apply_to_image
    img[i:i+1] = self._benchmark_wrapper(img[i:i+1], params['sigmas'][j][d], d)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 157, in _benchmark_wrapper
    blur_dimension(dummy_img, sigma, dim_to_blur, force_use_fft=False)
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgeneratorsv2/transforms/noise/gaussian_blur.py", line 63, in blur_dimension
    img_padded = pad(img, padding, mode="reflect")
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/torch/nn/functional.py", line 5096, in pad
    return torch._C._nn.pad(input, pad, mode, value)
RuntimeError: Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
Exception in background worker 3:
 Argument #8: Padding size should be less than the corresponding input dimension, but got: padding (2, 2) at dimension 1 of input [1, 2, 256, 256]
using pin_memory on device 0

This is the configuration used by this training:
Configuration name: 3d_fullres_b16_p2
 {'data_identifier': 'nnUNetPlans_3d_fullres', 'preprocessor_name': 'DefaultPreprocessor', 'batch_size': 16, 'patch_size': [2, 256, 256], 'median_image_size_in_voxels': [37.0, 256.0, 256.0], 'spacing': [1.0, 1.0, 1.0], 'normalization_schemes': ['ZScoreNormalization'], 'use_mask_for_norm': [False], 'resampling_fn_data': 'resample_data_or_seg_to_shape', 'resampling_fn_seg': 'resample_data_or_seg_to_shape', 'resampling_fn_data_kwargs': {'is_seg': False, 'order': 3, 'order_z': 0, 'force_separate_z': None}, 'resampling_fn_seg_kwargs': {'is_seg': True, 'order': 1, 'order_z': 0, 'force_separate_z': None}, 'resampling_fn_probabilities': 'resample_data_or_seg_to_shape', 'resampling_fn_probabilities_kwargs': {'is_seg': False, 'order': 1, 'order_z': 0, 'force_separate_z': None}, 'architecture': {'network_class_name': 'dynamic_network_architectures.architectures.unet.PlainConvUNet', 'arch_kwargs': {'n_stages': 7, 'features_per_stage': [32, 64, 128, 256, 320, 320, 320], 'conv_op': 'torch.nn.modules.conv.Conv3d', 'kernel_sizes': [[3, 3, 3], [1, 3, 3], [1, 3, 3], [1, 3, 3], [1, 3, 3], [1, 3, 3], [1, 3, 3]], 'strides': [[1, 1, 1], [2, 2, 2], [1, 2, 2], [1, 2, 2], [1, 2, 2], [1, 2, 2], [1, 2, 2]], 'n_conv_per_stage': [2, 2, 2, 2, 2, 2, 2], 'n_conv_per_stage_decoder': [2, 2, 2, 2, 2, 2], 'conv_bias': True, 'norm_op': 'torch.nn.modules.instancenorm.InstanceNorm3d', 'norm_op_kwargs': {'eps': 1e-05, 'affine': True}, 'dropout_op': None, 'dropout_op_kwargs': None, 'nonlin': 'torch.nn.LeakyReLU', 'nonlin_kwargs': {'inplace': True}}, '_kw_requires_import': ['conv_op', 'norm_op', 'dropout_op', 'nonlin']}, 'batch_dice': False} 

These are the global plan.json settings:
 {'dataset_name': 'Dataset105_Bolus3D_256x256', 'plans_name': 'nnUNetPlans', 'original_median_spacing_after_transp': [1.0, 1.0, 1.0], 'original_median_shape_after_transp': [37, 256, 256], 'image_reader_writer': 'SimpleITKIO', 'transpose_forward': [0, 1, 2], 'transpose_backward': [0, 1, 2], 'experiment_planner_used': 'ExperimentPlanner', 'label_manager': 'LabelManager', 'foreground_intensity_properties_per_channel': {'0': {'max': 162.0, 'mean': 43.26955032348633, 'median': 40.0, 'min': 0.0, 'percentile_00_5': 6.0, 'percentile_99_5': 110.0, 'std': 20.55450439453125}}} 

2026-04-06 20:33:26.803577: Unable to plot network architecture: nnUNet_compile is enabled!
2026-04-06 20:33:26.856564: 
2026-04-06 20:33:26.857304: Epoch 0
2026-04-06 20:33:26.857950: Current learning rate: 0.01
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/bin/nnUNetv2_train", line 6, in <module>
    sys.exit(run_training_entry())
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/run/run_training.py", line 266, in run_training_entry
    run_training(args.dataset_name_or_id, args.configuration, args.fold, args.tr, args.p, args.pretrained_weights,
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/run/run_training.py", line 207, in run_training
    nnunet_trainer.run_training()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py", line 1375, in run_training
    train_outputs.append(self.train_step(next(self.dataloader_train)))
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 196, in __next__
    item = self.__get_next_item()
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/site-packages/batchgenerators/dataloading/nondet_multi_threaded_augmenter.py", line 181, in __get_next_item
    raise RuntimeError("One or more background workers are no longer alive. Exiting. Please check the "
RuntimeError: One or more background workers are no longer alive. Exiting. Please check the print statements above for the actual error message
Exception in thread Thread-3 (results_loop):
Traceback (most recent call last):
  File "/home/woody/iwb3/iwb3120h/software/private/conda/envs/dl_env_nnunet/lib/python3.10/threading.py", line 1016, in _bootstrap_inner
```

In comparison, the training of the other larger z-dimension patch_sizes worked fine.

After changing the code, I deleted all trainings and started all trainings again, such that
all patch_size configurations are trained with the same padding mode in gaussian_blur.py, and I therefore only 
compare, how larger z-dimension patch_sizes lead to other/larger dice scores (instead of using another 
mode only for p01 and p02).