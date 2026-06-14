# U-Mamba2 for VFSS Bolus Segmentation

Note: The directory `Baseline models/temporal models/U-Mamba2` contains a modified version of the U-Mamba2 codebase,
originally developed by (https://github.com/zhiqin1998/U-Mamba2).

The original code is licensed under the Creative Commons Attribution-NonCommercial 4.0 International Public License.

The full license text can be found at `Baseline models/temporal models/U-Mamba2/LICENSE`.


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


## Modifications to the original code by Nick

All changes are identical to the changes that have been made to the original nnunetv2 code, as can be seen in 
[Dataset105.md](../nnUNet3d/nnUNet_raw/Dataset105_Bolus3D_256x256/Dataset105.md).

- Adjustments were made to the data augmentation strategies to align with the requirements of the VFSS videos
- Adjustments were made to the file to change cropping behaviour to no cropping
- 
