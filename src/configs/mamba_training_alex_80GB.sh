#!/bin/bash -l
#SBATCH --job-name=config06-2_pipeline_mamba_training  # TODO change name
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80  # Add or remove this 80GB constraint, depending if 40GB are enough
#SBATCH --time=24:00:00
#SBATCH --output=logs/pipeline_mamba_training_%A_fold%a.out
#SBATCH --array=0-4
#SBATCH --export=NONE

# Info to start this batch script. Use the argument after the .sh batch script to pass the number of frames per clip:
#sbatch mamba_training.sh 1
#sbatch mamba_training.sh 4
#sbatch mamba_training.sh 8
#sbatch mamba_training.sh 12

# Add exports to have internet access for DINO
#export http_proxy=http://proxy.nhr.fau.de:80
#export https_proxy=http://proxy.nhr.fau.de:80
#export HTTP_PROXY=http://proxy.nhr.fau.de:80
#export HTTPS_PROXY=http://proxy.nhr.fau.de:80

# Ensures the current terminal variables are not copied to the HPC
unset SLURM_EXPORT_ENV

# Load the conda module and activate the deep learning environment
# Had to change for Alex cluster (instead of using module load python/3.12-conda):
module load python/3.12-base
module load cuda/12.8.1

conda activate dl_env_mamba

# project directory
cd /home/woody/iwb3/iwb3120h/master_thesis

CONFIG="config06-2_mamba_blocks_6"  # TODO change config
FOLD=$SLURM_ARRAY_TASK_ID
NUM_FRAMES=$1  # Reads the first argument passed to sbatch

# Create log directory if it does not exist
mkdir -p logs

echo "======================================================"
echo "Start training for config: $CONFIG --- Fold: $FOLD"
echo "Job ID: $SLURM_JOB_ID, Array Task ID: $SLURM_ARRAY_TASK_ID"
if [ -n "$NUM_FRAMES" ]; then
    echo "Overriding num_frames to: $NUM_FRAMES"
fi
echo "======================================================"

# Build the python command
COMMAND="python src/train.py $CONFIG $FOLD"

# If NUM_FRAMES was provided, append it to the command
if [ -n "$NUM_FRAMES" ]; then
    COMMAND="$COMMAND training.num_frames=$NUM_FRAMES"
fi


echo "Executing: $COMMAND"

# Moves the log file upon normal completion (EXIT) or SLURM timeout (SIGTERM) into the checkpoint folder
trap 'mv "$SLURM_SUBMIT_DIR/logs/pipeline_mamba_training_${SLURM_ARRAY_JOB_ID}_fold${FOLD}.out" "src/checkpoints/$CONFIG/nf${NUM_FRAMES}/fold${FOLD}/"' EXIT SIGTERM

# Runs the command in the background using &
eval $COMMAND &
# Wait for the background process to finish. Logic needed to move log file if job ends due to time limit.
wait $!