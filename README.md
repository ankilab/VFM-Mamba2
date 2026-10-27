# State Space Models for Temporal Medical Image Segmentation

This repository contains the code and experiment files developed for temporal bolus segmentation in videofluoroscopic swallowing studies (VFSS). The proposed pipeline combines a frame-wise foundation-model encoder, Mamba-2 for temporal processing, and a segmentation decoder. 
Although developed and evaluated on VFSS data, the implementation in `src/` could also be adapted to other image-sequence datasets.

## Repository structure

- `src/`: proposed segmentation pipeline, including training, inference, model components, configurations, and checkpoints
- `Datasets/`: the received, corrected, and resized versions of the VFSS dataset
- `Baseline models/temporal models/`: temporal nnU-Net and U-Mamba2 baselines
- `scripts/`: evaluation, plotting scripts

## Dataset versions

- `Datasets/old_dataset_complete_raw/` is the original dataset version.
- `Datasets/corrected_dataset_raw/` contains the corrected data and patient-based dataset splits.
- `Datasets/corrected_dataset_raw_256x256/` contains the corrected data resized to 256 × 256 pixels and was used for the final experiments in this project. The patient-level partitions are recorded in `splits_final.json`.

## Training the proposed pipeline

Training is controlled through YAML files in `src/configs/`. Use [`base_config.yaml`](src/configs/base_config.yaml) as a template, save the experiment as a new configuration and set hyperparameters as required.

From the repository root, a single fold can be trained with:

```bash
python src/train.py <config_name> <fold>
```

The configuration is passed without the `.yaml` extension. Individual values can also be overridden from the command line, for example:

```bash
python src/train.py my_experiment 0 training.num_frames=12
```

For five-fold training on a HPC cluster, see [`mamba_training_alex_80GB.sh`](src/configs/mamba_training_alex_80GB.sh). For example:

```bash
cd src/configs
sbatch mamba_training_alex_80GB.sh 12
```

### Model weights
Trained model checkpoints are not included in this repository. 

The pretrained vision foundation model weights are expected to be in `src/weights/foundation_models/` during training 
and inference.

## Baseline models

The (temporal) baselines are located in `Baseline models/temporal models/`.

### nnU-Net 3D

nnU-Net 3D was used as a temporal baseline by treating time as the third input dimension. 
The final experiments used `Dataset105_Bolus3D_256x256`; 
the conversion from the corrected 256 x 256 dataset is implemented in [`prepare_nnUNet_dataset.py`](Baseline%20models/temporal%20models/nnUNet3d/prepare_nnUNet_dataset.py).

Further details are provided in:

- [nnU-Net 3D temporal-baseline workflow](Baseline%20models/temporal%20models/nnUNet3d/nnUNet3d%20as%20temporal%20baseline.md)
- [Dataset105 preparation and implementation notes](Baseline%20models/temporal%20models/nnUNet3d/nnUNet_raw/Dataset105_Bolus3D_256x256/Dataset105.md)
- [nnU-Net plan configurations for different temporal patch sizes](Baseline%20models/temporal%20models/nnUNet3d/nnUNet_preprocessed/Dataset105_Bolus3D_256x256/nnUNetPlans%20Configurations%20for%20different%20patch%20sizes.md)

### U-Mamba2

The adapted U-Mamba2 implementation, environment setup, dataset preparation, and training commands are documented in the [U-Mamba2 VFSS README](Baseline%20models/temporal%20models/U-Mamba2/Readme_U-Mamba2_for_VFSS.md).

## License and third-party code

Original code in this repository (`src/`, `scripts/`, `Datasets/*.py`) is released under the MIT License (see `LICENSE`).
Third-party code keeps its original license:

- `Baseline models/temporal models/nnUNet3d/nnUNet_source_code/`: nnU-Net v2.8.0 (https://github.com/MIC-DKFZ/nnUNet),
  Apache-2.0 (see `LICENSE` in that folder).
- `Baseline models/temporal models/U-Mamba2/code/`: U-Mamba2 (https://github.com/zhiqin1998/U-Mamba2, commit 2046d29),
  a fork of nnU-Net v2.6.2. U-Mamba2 contributions: Attribution-NonCommercial 4.0 International (see `code/LICENSE`);
  nnU-Net-derived code: Apache-2.0 (license text: `Baseline models/temporal models/nnUNet3d/nnUNet_source_code/LICENSE`).
- `src/dataset.py`: `_get_training_transforms` adapted from nnU-Net (Apache-2.0, DKFZ).


## Author

Nick Rupprecht\
2026