#!/bin/bash -l
#SBATCH --job-name=p01_to_p16_umamba2_training_array_of_patch_size_zDim
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1  # Add additional --constraint flag to use explicitly 80GB VRAM
#SBATCH --time=24:00:00
#SBATCH --array=0-29
#SBATCH --output=1st_run_logs/umamba2_training_array_%A_%a.out
#SBATCH --export=NONE

# This bash script trains for all defined CONFIGS, see below. Additionally, data is pushed to SSD for faster Input usage,
# but the training results are always saved directly on the network $WORK (because if the training would stop, the
# results would still be saved this way.


# Ensures the current terminal variables are not copied to the HPC
unset SLURM_EXPORT_ENV

# Load the conda module and activate the deep learning environment
module load python/3.12-base  # change to use TinyGPU / Alex cluster
module load cuda/12.8.1
conda activate dl_env_umamba2

# Grid Search -> Hyperparameter patch_size are switched through CONFIGS
# SLURM_ARRAY_TASK_ID is between 0 and 29 (because 6 different configs * 5 folds = 30)
# The modulo (%) calculates the six config indices (0-5), the division (/) gets the five folds (0-4)
CONFIG_INDEX=$((SLURM_ARRAY_TASK_ID % 6))
FOLD=$((SLURM_ARRAY_TASK_ID / 6))


# Different configurations - batch_size b = 16 & patch_size in z-dimension of 1, 2, ..., 32 (image is 256x256)
# those configs have been defined in nnUNetPlan.json
CONFIGS=(
    "3d_fullres_b16_p01"
    "3d_fullres_b16_p02"
    "3d_fullres_b16_p04"
    "3d_fullres_b16_p08"
    "3d_fullres_b16_p12"
    "3d_fullres_b16_p16"
    # b16p32 training on 80GB A100!
)
CURRENT_CONFIG=${CONFIGS[$CONFIG_INDEX]}

# Defines the absolute path on the $WORK drive for U-Mamba2
PROJECT_DIR="$WORK/master_thesis/Baseline models/temporal models/U-Mamba2"

# Hybrid I/O Setup
# Read data from fast node-local SSD ($TMPDIR)
export nnUNet_preprocessed="$TMPDIR/nnUNet_preprocessed"
# Writes checkpoints directly to permanent storage ($WORK) to avoid data loss on timeout (after 24h)
export nnUNet_results="$PROJECT_DIR/nnUNet_results"

# Raw data stays in the nnUNet3d baseline folder
export nnUNet_raw="$WORK/master_thesis/Baseline models/temporal models/nnUNet3d/nnUNet_raw"

# Copy the preprocessed data to the local SSD
echo "Copying preprocessed data to $TMPDIR..."
mkdir -p "$nnUNet_preprocessed"
cp -r "$PROJECT_DIR/nnUNet_preprocessed/Dataset105_Bolus3D_256x256" "$nnUNet_preprocessed/"


echo "======================================================"
echo "Start training for config: $CURRENT_CONFIG --- Fold: $FOLD"
echo "Job ID: $SLURM_JOB_ID --- Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "======================================================"

# The following leads to an auto-resume. If the training did not finish in the allocated 24h, this bash script can
# now simply be started again and it checks for all folds if the training has to resume or is already done.
# The folder name now includes the custom trainer "nnUNetTrainer_VFSS"
RESULT_FOLD_DIR="$nnUNet_results/Dataset105_Bolus3D_256x256/nnUNetTrainer_VFSS__nnUNetPlans__${CURRENT_CONFIG}/fold_${FOLD}"
FINAL_MODEL="$RESULT_FOLD_DIR/checkpoint_final.pth"
LATEST_MODEL="$RESULT_FOLD_DIR/checkpoint_latest.pth"

if [ -f "$FINAL_MODEL" ]; then
    echo "Status: Training already 100% completed. Exiting job."
    exit 0
elif [ -f "$LATEST_MODEL" ]; then
    echo "Status: Found interrupted training. Resuming from latest checkpoint..."
    nnUNetv2_train 105 "$CURRENT_CONFIG" $FOLD -tr nnUNetTrainer_VFSS --c  # using custom trainer nnUNetTrainer_VFSS
else
    echo "Status: No previous training found. Starting fresh..."
    nnUNetv2_train 105 "$CURRENT_CONFIG" $FOLD -tr nnUNetTrainer_VFSS  # using custom trainer nnUNetTrainer_VFSS
fi