"""
Configuration file containing all hyperparameters and global constants.
"""

# Base paths
BASE_PATH = "/kaggle/input/ultrasound-dataset/uclm_separated/"

# Data configuration
CATEGORIES = ["benign", "malign", "normal"]
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Training hyper-parameters
EPOCHS = 50
LEARNING_RATE = 1e-4

# Global settings
RANDOM_STATE = 42
