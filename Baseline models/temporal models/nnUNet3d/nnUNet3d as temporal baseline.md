# nnUNet3d as a temporal baseline

Trained on Nifti files, which are images stacked behind each other to create
a volume of images, which belong to the same video. Therefore temporal 
information can be integrated.

Trained on Etna Workstation! (And later also on HPC, Dataset104 and higher)

## 1. Data Preparation
The used dataset to train nnUNet3d here is [corrected_dataset_raw](../../../Datasets/corrected_dataset_raw).
This dataset has been converted to a nnUNet friendly dataset through the
script [prepare_nnUNet_dataset.py](prepare_nnUNet_dataset.py).


After using nnUNetv2_plan_and_preprocess the nnUNet_preprocessed folder will be created.
Inside of this folder, the file splits_final.json has to be moved from nnUNet_raw to 
nnUNet_preprocessed. nnUNet uses this JSON file to determine the splits for 5-fold cross-validation.


Die Ordner imagesTs und labelsTs wurden zwar direkt mit erstellt und liegen auch bereits in den nnUNet_raw Ordner mit
drin (um später die Evaluation durchführen zu können), diese Daten werden aber selbstverständlich zu keiner Zeit für 
das Training angeschaut. Tatsächlich werden für das Training um noch einmal mehr sicherzugehen nur die Ordner imagesTr
und labelsTr zu RDP kopiert und dort zum Trainieren verwendet.


Dataset is called Dataset103_Bolus3D

## 2. Set Environment Variables in Windows PowerShell
Open the terminal at the location of the three folder nnUNet_raw, nnUNet_preprocessed,..

```bash
$env:nnUNet_raw = "$PWD\nnUNet_raw"
$env:nnUNet_preprocessed = "$PWD\nnUNet_preprocessed"
$env:nnUNet_results = "$PWD\nnUNet_results"
```

## 3. nnUNet preprocessing
nnUNetv2_plan_and_preprocess -d 103 -c 3d_fullres

3d_fullres for real 3d preprocessing / training

nnUNetv2 seems to automatically copy the splits_final.json file from nnUNet_raw to nnUNet_preprocessed, therefore
no manual copying has to be done.

Quite an interesting line during preprocessing (see [nnUNetPlans.json](nnUNet_preprocessed/Dataset103_Bolus3D/nnUNetPlans.json)):
    
    "original_median_spacing_after_transp": [
        1.0,
        1.0,
        1.0
    ],
    "original_median_shape_after_transp": [
        37,
        498,
        512
    ]

-> So the median shape in z-direction seems to be 37, which means that there are in median 37 images per video.

## 4. Step: Train nnUNet

Start Fold 0:

nnUNetv2_train 103 3d_fullres 0 --npz

### Start model training for all other folds (1-4) automatically successively:
nnUNetv2_train 103 3d_fullres 1 --npz ; nnUNetv2_train 103 3d_fullres 2 --npz ; nnUNetv2_train 103 3d_fullres 3 --npz ; nnUNetv2_train 103 3d_fullres 4 --npz


# Custom Trainer (venv change)
Instead of changing the source code in nnunetv2 directly, it would be better
scientific practice to create a custom trainer for nnUNet.

Therefore a new custom trainer has been created now. See custom trainer here:
[nnUNetTrainer_VFSS.py](nnUNet_source_code/nnunetv2/training/nnUNetTrainer/variants/nnUNetTrainer_VFSS.py)

This custom trainer is important for the corrected data augmentation,
specifically to have only data augmentation, which makes sense in 
the context of VFSS videos.

Changes explained in:
[Dataset105.md](nnUNet_raw/Dataset105_Bolus3D_256x256/Dataset105.md).