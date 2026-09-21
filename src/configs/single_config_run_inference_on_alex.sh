#!/bin/bash -l
#SBATCH --job-name=config05-8_val_inference_pipeline  # TODO
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --time=08:00:00
#SBATCH --output=logs/inference_pipeline_%A_task%a.out
#SBATCH --export=NONE

# Ensures the current terminal variables are not copied to the HPC
unset SLURM_EXPORT_ENV

# Load the conda module and activate the deep learning environment
module load python/3.12-base
module load cuda/12.8.1
conda activate dl_env_mamba

#export http_proxy=http://proxy.nhr.fau.de:80
#export https_proxy=http://proxy.nhr.fau.de:80
#export HTTP_PROXY=http://proxy.nhr.fau.de:80
#export HTTPS_PROXY=http://proxy.nhr.fau.de:80

# Navigate to the project directory
cd /home/woody/iwb3/iwb3120h/master_thesis


# Extract the specific config for this array task (0 to 4)
CONFIG="config06-2_mamba_blocks_6"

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
COMMAND="python src/inference.py $CONFIG"  # --override training.num_frames=12

echo "Executing: $COMMAND"
eval $COMMAND