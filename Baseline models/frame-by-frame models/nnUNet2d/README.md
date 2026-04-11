# nnUNet2d as a frame-by-frame baseline

Directly trained on the PNG images. Trained on K2 Workstation!

Dataset is called Dataset102_Bolus2D

## 1. Data Preparation
The script to create the data preprocessing to create the nnUNet_raw folder is placed here: 
[prepare_nnUNet_dataset.py](../../temporal%20models/nnUNet3d/prepare_nnUNet_dataset.py)
(../../temporal%20models/nnUNet3d/prepare_nnUNet_dataset.py)


## 2. Set Environment Variables in Windows PowerShell
Open the terminal at the location of the three folder nnUNet_raw, nnUNet_preprocessed,..

```bash
$env:nnUNet_raw = "$PWD\nnUNet_raw"
$env:nnUNet_preprocessed = "$PWD\nnUNet_preprocessed"
$env:nnUNet_results = "$PWD\nnUNet_results"
```

## 3. Preprocessing

nnUNetv2_plan_and_preprocess -d 102 -c 2d

nnUNetv2 seems to automatically copy the splits_final.json file from nnUNet_raw to nnUNet_preprocessed, therefore
no manual copying has to be done.

## 4. Step: Train nnUNet
Start model training via this command in CLI:  
nnUNetv2_train 102 2d 0 --npz

102 is the Dataset ID   
2d is because of 2d images (one could also do 3d for 3d volumes e.g.)  
0 because of Fold 0 -> Do this 5 times to train on all 5-folds  
--npz flag to save also the exact probabilities (softmax-outputs) instead of only saving the segmentation masks (0 or 1)

### Start model training for all other folds (1-4) automatically successively:
nnUNetv2_train 102 2d 1 --npz && nnUNetv2_train 102 2d 2 --npz && nnUNetv2_train 102 2d 3 --npz && nnUNetv2_train 102 2d 4 --npz

### Or start directly for all folds in Windows Powershell use semicolon for seperation:
nnUNetv2_train 102 2d 0 --npz ; nnUNetv2_train 102 2d 1 --npz ; nnUNetv2_train 102 2d 2 --npz ; nnUNetv2_train 102 2d 3 --npz ; nnUNetv2_train 102 2d 4 --npz

## 5. Save the terminal as a txt file for later evidence


# Information / Comparison between the [old_nnUNet_with_data_leakage](../old_nnUNet_with_data_leakage) and this nnUnet2d training
The dice score dropped significantly from nearly 90% to a bit over 80%. This is probably because of the use of the now
[corrected_dataset_raw](../../../Datasets/corrected_dataset_raw) instead of [old_dataset_complete_raw](../../../Datasets/old_dataset_complete_raw).
The corrected dataset has been made by a strictly patient-level split, hence there is no patient (even with different
videos), who is in different splits (e.g. train and validation). Therefore the lower dice score is a good sign or better
said the correct dice score of the nnUNet2d.