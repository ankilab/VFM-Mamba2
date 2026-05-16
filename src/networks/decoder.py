"""
This is the decoder to generate the 3D bolus mask volume from the temporal Mamba embeddings. Additionally, skip
connections can be used for further information gain, on the one hand directly from the VFSS image/video and on the
other hand, from the feature maps of the foundation model.
"""

