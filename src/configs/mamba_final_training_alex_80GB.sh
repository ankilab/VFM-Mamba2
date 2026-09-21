#!/bin/bash -l
#SBATCH --job-name=config08-0_pipeline_mamba_training
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --time=24:00:00
#SBATCH --output=logs/config08-0_final_training_%j.out
#SBATCH --export=NONE


# Ensures the current terminal variables are not copied to the HPC
unset SLURM_EXPORT_ENV

# Load the conda module and activate the deep learning environment
# Had to change for Alex cluster (instead of using module load python/3.12-conda):
module load python/3.12-base
module load cuda/12.8.1

conda activate dl_env_mamba

# project directory
cd /home/woody/iwb3/iwb3120h/master_thesis

CONFIG="config08-0_deployment"

echo "======================================================"
echo "Final training with config: $CONFIG"
echo "Job ID: $SLURM_JOB_ID"
echo "======================================================"

echo "Executing: python src/train.py $CONFIG"

python src/train.py $CONFIG