#!/bin/bash -l
#SBATCH --job-name=val_inference_pipeline
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --time=08:00:00
#SBATCH --output=logs/inference_pipeline_%A_task%a.out
#SBATCH --array=0-3  # TODO change
#SBATCH --export=NONE

# Ensures the current terminal variables are not copied to the HPC
unset SLURM_EXPORT_ENV

# Load the conda module and activate the deep learning environment
module load python/3.12-base
module load cuda/12.8.1
conda activate dl_env_mamba

# Navigate to the project directory
cd /home/woody/iwb3/iwb3120h/master_thesis

# Array containing all configurations
CONFIGS=(  # TODO change configs and array number at the top
    "config01-1_DiceCE_loss"
    "config03-0_skip_connection_from_raw"
    "config03-1_skip_connection_from_foundation"
    "config03-2_skip_connection_both"
)

# Extract the specific config for this array task (0 to 4)
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

# Create log directory if it does not exist
mkdir -p logs

echo "======================================================"
echo "Start Validation Inference"
echo "Config: $CONFIG"
echo "Job ID: $SLURM_JOB_ID, Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Mode: Auto-discovering all nf<N> folders"
echo "======================================================"

# Run inference without fold argument (runs all 5 folds) and without override
# (auto-discovers nf1, nf4, nf8, nf12). Runs both sliding_window and full_video by default.
COMMAND="python src/inference.py $CONFIG"

echo "Executing: $COMMAND"
eval $COMMAND