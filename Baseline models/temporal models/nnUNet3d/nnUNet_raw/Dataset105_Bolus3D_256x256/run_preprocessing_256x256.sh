#!/bin/bash -l
#SBATCH --job-name=nnunet_pre_256X256
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:20:00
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
mkdir -p $nnUNet_raw
mkdir -p $nnUNet_preprocessed
mkdir -p $nnUNet_results

# Copy the raw dataset (Dataset105) from $WORK to the SSD for maximum I/O throughput
echo "Copying raw data to $TMPDIR..."
cp -r "$PROJECT_DIR/nnUNet_raw/Dataset105_Bolus3D_256x256" "$nnUNet_raw/"

# Run planning and preprocessing for 3D full resolution on the new dataset ID
echo "Starting nnUNet preprocessing..."
nnUNetv2_plan_and_preprocess -d 105 -c 3d_fullres --verify_dataset_integrity

# Copy the generated plans and preprocessed data back to the $WORK directory
echo "Copying preprocessed data back to $WORK..."
# Explicitly create the target directory on $WORK first to prevent cp from renaming the folder
mkdir -p "$PROJECT_DIR/nnUNet_preprocessed"
cp -r "$nnUNet_preprocessed/Dataset105_Bolus3D_256x256" "$PROJECT_DIR/nnUNet_preprocessed/"