"""
config.py - Project Configuration
==================================
Centralizes all configurable parameters for reproducibility and easy adjustment.
All paths, hyperparameter grids, and random seeds are defined here so that
experiments can be reproduced by simply running main.py.
"""

import os

# ============================================================
# Paths
# ============================================================
# Dataset path is relative to this file's directory; adjust if needed.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_ROOT, "..", "dataset", "pmsm_temperature", "measures_v2.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")

# ============================================================
# Reproducibility
# ============================================================
RANDOM_SEED = 42

# ============================================================
# Data Splitting
# ============================================================
# We use session-level (profile_id) splitting instead of random row splitting
# to avoid data leakage from temporal autocorrelation within sessions.
TEST_SIZE = 0.2  # ~20% of sessions held out for testing

# ============================================================
# Sampling
# ============================================================
# The full dataset has ~1.33M rows. KNN and clustering are computationally
# expensive on the full set, so we use stratified sampling for those tasks.
# With only ~4GB RAM, we must sample the dataset for all operations.
# Each profile is sampled proportionally to maintain representativeness.
GLOBAL_SAMPLE_SIZE = 50000  # ~3.8% of the full 1.33M rows
CLUSTERING_SAMPLE_SIZE = 8000
KNN_SAMPLE_SIZE = 20000

# ============================================================
# Feature Engineering
# ============================================================
# Target variable
TARGET_COL = "pm"

# Columns to drop before modeling:
# - profile_id is a session identifier, not a predictive feature
# - i_q and torque have r=0.996 (near-perfect collinearity); drop torque
#   because i_q is a direct electrical measurement while torque is derived
COLS_TO_DROP = ["profile_id", "torque"]

# ============================================================
# Clustering Hyperparameters
# ============================================================
KMEANS_K_RANGE = range(2, 11)  # Test k from 2 to 10
AGGLOM_N_CLUSTERS = [2, 3, 4, 5]
AGGLOM_LINKAGES = ["ward", "complete", "average"]

# ============================================================
# Regression Model Hyperparameter Grids
# ============================================================
RIDGE_PARAM_GRID = {
    "alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
}

KNN_PARAM_GRID = {
    "n_neighbors": [3, 5, 9],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan"]
}

RF_PARAM_GRID = {
    "n_estimators": [50, 100],
    "max_depth": [10, 20],
    "min_samples_leaf": [5, 10]
}

# ============================================================
# Cross-Validation
# ============================================================
CV_FOLDS = 5

# ============================================================
# Visualization
# ============================================================
FIGURE_DPI = 150
FIGURE_FORMAT = "png"
