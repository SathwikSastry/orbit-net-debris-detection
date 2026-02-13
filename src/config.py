"""
Configuration file for Orbital Debris Detection System.

Contains all hyperparameters, paths, and model configurations
for reproducible training and evaluation.

Author: Research Team
Date: February 2026
"""

import os

# ================== PROJECT PATHS ==================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
DEBRIS_DIR = os.path.join(DATASET_DIR, 'debris')
NON_DEBRIS_DIR = os.path.join(DATASET_DIR, 'non_debris')

# Output directories
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
PLOTS_DIR = os.path.join(OUTPUTS_DIR, 'plots')
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, 'predictions')

# Model paths
MODEL_PATH = os.path.join(MODELS_DIR, 'debris_cnn.h5')
HISTORY_PATH = os.path.join(MODELS_DIR, 'training_history.json')

# ================== IMAGE PARAMETERS ==================
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)

# Supported image formats
SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png']

# ================== TRAINING HYPERPARAMETERS ==================
# Data split
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# Training configuration
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001

# Optimizer
OPTIMIZER = 'adam'

# Loss and metrics
LOSS_FUNCTION = 'binary_crossentropy'
METRICS = ['accuracy']

# ================== DATA AUGMENTATION ==================
# Training augmentation parameters
ROTATION_RANGE = 20
ZOOM_RANGE = 0.15
WIDTH_SHIFT_RANGE = 0.1
HEIGHT_SHIFT_RANGE = 0.1
HORIZONTAL_FLIP = True
BRIGHTNESS_RANGE = [0.8, 1.2]
FILL_MODE = 'nearest'

# Validation augmentation (only rescaling)
RESCALE = 1./255

# ================== MODEL ARCHITECTURE ==================
# Convolutional layers configuration
CONV_FILTERS = [32, 64, 128, 256]  # Number of filters per Conv2D layer
KERNEL_SIZE = (3, 3)
POOL_SIZE = (2, 2)

# Regularization
DROPOUT_RATE = 0.5
USE_BATCH_NORM = True

# Dense layers
DENSE_UNITS = [512, 256]  # Units in fully connected layers

# ================== CALLBACKS ==================
# Early stopping
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MONITOR = 'val_loss'
EARLY_STOPPING_MODE = 'min'
RESTORE_BEST_WEIGHTS = True

# Model checkpoint
CHECKPOINT_MONITOR = 'val_accuracy'
CHECKPOINT_MODE = 'max'
SAVE_BEST_ONLY = True

# ================== EVALUATION ==================
# Classification threshold
CLASSIFICATION_THRESHOLD = 0.5

# Class names
CLASS_NAMES = ['non_debris', 'debris']

# ================== LOGGING ==================
VERBOSE = 1  # 0: silent, 1: progress bar, 2: one line per epoch

# ================== VISUALIZATION ==================
PLOT_STYLE = 'seaborn-v0_8-darkgrid'
FIGURE_SIZE = (12, 5)
CONFUSION_MATRIX_CMAP = 'Blues'

# Sample predictions display
NUM_SAMPLE_PREDICTIONS = 9

# ================== INFERENCE ==================
# Confidence threshold for high-confidence predictions
HIGH_CONFIDENCE_THRESHOLD = 0.8
LOW_CONFIDENCE_THRESHOLD = 0.2


def create_directories():
    """
    Create all necessary directories if they don't exist.
    
    This ensures the project structure is properly initialized.
    """
    directories = [
        MODELS_DIR,
        OUTPUTS_DIR,
        PLOTS_DIR,
        PREDICTIONS_DIR,
        DEBRIS_DIR,
        NON_DEBRIS_DIR
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print(f"✓ Project directories created/verified")


def print_config():
    """
    Print current configuration for debugging and verification.
    """
    print("\n" + "="*60)
    print("ORBITAL DEBRIS DETECTION - CONFIGURATION")
    print("="*60)
    print(f"Image Size: {IMG_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Train/Val Split: {TRAIN_SPLIT}/{VAL_SPLIT}")
    print(f"Model Path: {MODEL_PATH}")
    print("="*60 + "\n")


if __name__ == "__main__":
    create_directories()
    print_config()
