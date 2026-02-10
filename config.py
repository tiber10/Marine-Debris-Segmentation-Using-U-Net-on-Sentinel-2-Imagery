"""
Configuration for 128x128 Marine Debris Segmentation Pipeline.
Split: 60% Train | 20% Validation | 20% Test
"""

import os
import torch
import numpy as np
import random

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths
DATASET_PATH = "Final_data"
OUTPUT_FOLDER = "Result_128"
CACHE_FOLDER = os.path.join(OUTPUT_FOLDER, "cache")

# Patch extraction
ORIGINAL_PATCH_SIZE = 256
SMALL_PATCH_SIZE = 16
SLIDING_WINDOW_STRIDE = 8
NUM_BANDS = 11
PATCH_SIZE = 128

# Training
BATCH_SIZE = 16
NUM_EPOCHS = 100
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 1.5e-4
WARMUP_EPOCHS = 20

# Classes
MARINE_DEBRIS_CLASS = 1
DEBRIS_TO_NON_DEBRIS_RATIO = 2

# Dataset split
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

# Output folder structure
PLOT_SUBDIRS = [
    "plots/01_training_loss",
    "plots/02_training_accuracy",
    "plots/03_training_precision",
    "plots/04_training_recall",
    "plots/05_training_specificity",
    "plots/06_training_f1_score",
    "plots/07_training_iou",
    "plots/08_training_dice",
    "plots/09_training_balanced_accuracy",
    "plots/10_training_mcc",
    "plots/11_training_kappa",
    "plots/12_training_gmean",
    "plots/13_training_informedness",
    "plots/14_training_markedness",
    "plots/15_training_threat_score",
    "plots/16_learning_rate",
    "plots/20_confusion_matrix_train_counts",
    "plots/21_confusion_matrix_train_percentages",
    "plots/22_confusion_matrix_validation_counts",
    "plots/23_confusion_matrix_validation_percentages",
    "plots/24_confusion_matrix_test_counts",
    "plots/25_confusion_matrix_test_percentages",
    "plots/30_roc_curve",
    "plots/31_precision_recall_curve",
    "plots/40_metric_comparisons",
    "plots/50_predictions",
]


def create_output_dirs():
    """Create all output directories."""
    base_dirs = [OUTPUT_FOLDER, CACHE_FOLDER,
                 os.path.join(OUTPUT_FOLDER, "model"),
                 os.path.join(OUTPUT_FOLDER, "metrics"),
                 os.path.join(OUTPUT_FOLDER, "plots"),
                 os.path.join(OUTPUT_FOLDER, "reports")]
    for d in base_dirs:
        os.makedirs(d, exist_ok=True)
    for sub in PLOT_SUBDIRS:
        os.makedirs(os.path.join(OUTPUT_FOLDER, sub), exist_ok=True)
