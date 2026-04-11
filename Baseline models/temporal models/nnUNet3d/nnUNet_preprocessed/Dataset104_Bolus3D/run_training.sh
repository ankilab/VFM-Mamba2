#!/bin/bash -l
#SBATCH --job-name=nnunet_train_b16_p32_512
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:4
#SBATCH --time=24:00:00
#SBATCH --export=NONE

# Ensures the current terminal variables are not copied to the HPC
unset SLURM_EXPORT_ENV

# Load the conda module and activate the deep learning environment
module load python/3.12-conda
conda activate dl_env_nnunet

# Defines the absolute path on the $WORK drive.
PROJECT_DIR="$WORK/master_thesis/Baseline models/temporal models/nnUNet3d"

# Route nnUNet environment variables to the fast node-local SSD ($TMPDIR)
export nnUNet_raw="$TMPDIR/nnUNet_raw"
export nnUNet_preprocessed="$TMPDIR/nnUNet_preprocessed"
export nnUNet_results="$TMPDIR/nnUNet_results"

# Create required directories on the SSD
mkdir -p $nnUNet_preprocessed
mkdir -p $nnUNet_results

# Copy the preprocessed data to the local SSD for maximum I/O throughput
echo "Copying preprocessed data to $TMPDIR..."
cp -r "$PROJECT_DIR/nnUNet_preprocessed/Dataset104_Bolus3D" "$nnUNet_preprocessed/"


# Start the training using the custom 32-depth configuration from nnUNetPlans.json
echo "Starting nnUNet training..."
nnUNetv2_train 104 3d_fullres_z_depth32 0 -num_gpus 4

# Copy the trained model weights and logs back to the $WORK directory
echo "Copying results data back to $WORK..."
# Explicitly create the target directory on $WORK first to prevent cp from renaming the folder
mkdir -p "$PROJECT_DIR/nnUNet_results"
cp -r "$nnUNet_results/Dataset104_Bolus3D" "$PROJECT_DIR/nnUNet_results/"