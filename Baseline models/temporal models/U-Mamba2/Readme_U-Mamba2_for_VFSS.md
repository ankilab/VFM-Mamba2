# U-Mamba2 for VFSS Bolus Segmentation

Note: The directory `Baseline models/temporal models/U-Mamba2/code` contains a modified version of the U-Mamba2 codebase,
originally developed by (https://github.com/zhiqin1998/U-Mamba2).

**Version Tracking:** The base code was downloaded from the `master` branch on June 14, 2026, 
corresponding to the original repository commit hash `2046d29785087b656ca69fa02dd40e43e69cfb42`.


The U-Mamba2 contributions are licensed under Creative Commons Attribution-NonCommercial 4.0 International (code/LICENSE); the code derived from nnU-Net is licensed under Apache-2.0.

The full license text can be found at [code/LICENSE](code/LICENSE).


## Citation
@inproceedings{u-mamba2,
   title={U-Mamba2: Scaling State Space Models for Dental Anatomy Segmentation in CBCT}, 
   author={Zhi Qin Tan and Xiatian Zhu and Owen Addison and Yunpeng Li},
   year={2025},
   booktitle={Medical Image Computing and Computer Assisted Intervention (MICCAI)},
   maintitle={Workshop on Oral and Dental Image Analysis (ODIN)},
}

@inproceedings{u-mamba2-ssl,
   title={U-Mamba2-SSL for Semi-Supervised Tooth and Pulp Segmentation in CBCT}, 
   author={Zhi Qin Tan and Xiatian Zhu and Owen Addison and Yunpeng Li},
   year={2025},
   booktitle={Medical Image Computing and Computer Assisted Intervention (MICCAI)},
   maintitle={Workshop on Oral and Dental Image Analysis (ODIN)},
}


## Modifications to the original code

Changes are identical to the changes that have been made to the original nnunetv2 code, as can be seen in 
[Dataset105.md](../nnUNet3d/nnUNet_raw/Dataset105_Bolus3D_256x256/Dataset105.md).

- Adjustments were made to the data augmentation strategies to align with the requirements of the VFSS videos
   via a custom trainer 
   [nnUNetTrainer_VFSS.py](code/nnunetv2/training/nnUNetTrainer/variants/nnUNetTrainer_VFSS.py).

- The function `crop_to_nonzero` in ``nnunetv2/preprocessing/cropping/cropping.py`` was replaced 
  with a bypass that returns the original data without cropping.

## Installation on HPC
```bash
module load python/3.12-conda
module load cuda/12.4.1
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80

# Create new conda env (U-Mamba2 wants Python 3.11)
conda create -n dl_env_umamba2 python=3.11 -y
conda activate dl_env_umamba2

# Installing PyTorch for CUDA 12.4
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Mamba install command as described by U-Mamba2 on A100
pip install causal-conv1d==1.5.2 mamba-ssm==2.2.5 --no-build-isolation

cd $WORK/master_thesis/Baseline models/temporal models/U-Mamba2/code
pip install -e .

# Had to change the transformers version, such that the code runs
pip uninstall transformers -y
pip install transformers==4.39.3
```

## Approach
- The `nnUNet_raw` folder [nnUNet3d/nnUNet_raw/Dataset105_Bolus3D_256x256](../nnUNet3d/nnUNet_raw/Dataset105_Bolus3D_256x256)
   is reused for the training of U-Mamba2.
- The ``nnUNet_preprocessing`` and ``nnUNet_results`` folder in [U-Mamba2]() are created for training of
   U-Mamba2.

```bash
# Reusing nnUNet_raw from nnUNet3d (with Dataset 105)
export nnUNet_raw="$WORK/master_thesis/Baseline models/temporal models/nnUNet3d/nnUNet_raw"
# Creating own folders for U-Mamba2 for the results
export nnUNet_preprocessed="$WORK/master_thesis/Baseline models/temporal models/U-Mamba2/nnUNet_preprocessed"
export nnUNet_results="$WORK/master_thesis/Baseline models/temporal models/U-Mamba2/nnUNet_results"
```



### U-Mamba2 (nnUNetv2) Preprocessing
```bash
nnUNetv2_plan_and_preprocess -d 105 -c 3d_fullres --verify_dataset_integrity
```

As in training of nnUNet3d the ``nnUNetPlans.json`` file is changed to generate the different patch sizes.
This has already been explained here 
[nnUNetPlans Configurations for different patch sizes.md](../nnUNet3d/nnUNet_preprocessed/Dataset105_Bolus3D_256x256/nnUNetPlans%20Configurations%20for%20different%20patch%20sizes.md).

Additionally these changes have been made to 
[nnUNetPlans.json](nnUNet_preprocessed/Dataset105_Bolus3D_256x256/nnUNetPlans.json):
- ``"network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet"`` has been changed
   to ``"network_class_name": "nnunetv2.nets.UMambaBot2"`` for all the different patch size configurations 
   3d_fullres_b16_p01 to 3d_fullres_b16_p32 to use U-Mamba2.
- Renamed `n_conv_per_stage` to `n_blocks_per_stage` in custom configurations (p01-p32) (and the
   other configs for completion). `n_conv_per_stage` was the wrong keyword for U-Mamba2: 
   `TypeError: ResidualEncoderUNet.__init__() got an unexpected keyword argument 'n_conv_per_stage'` 


### U-Mamba2 (nnUNetv2) Training Example
```bash
nnUNetv2_train 105 3d_fullres_b08_p32 0 -tr nnUNetTrainer_VFSS
```

Training is done via bash array script for each 5 folds per patch size configuration p01 to p32.
See bash script 
[run_training_array_U-Mamba2.sh](nnUNet_results/bash_script_and_logs/run_training_array_U-Mamba2.sh).

batch_size=16 with patch_size=32,256,256 (p32) lead to a Cuda OOM. Therefore, only for the p32 case
the batch_size is changed to 8.