# Infos about Dataset103

This dataset has been trained on Etna Workstation. Therefore, also the preprocessing has been done on Etna Workstation.
The images have been cropped automatically by nnUNet to get rid of the black borders. Since it only cropped a few pixels
at the border (e.g. 12 pixels) this should not be done anymore as Anki said. Therefore, I have to change that.

Additionally, the other Datasets Dataset104_.. and so on are just a copy of this dataset Dataset103_Bolus3D which are
used to train on HPC but with different batch_size and patch_size as discussed with Anki during the 1st 2on1 meeting.