# PMSM Motor Temperature Prediction

BITMZ033 Machine Learning Final Assignment - Electric Motor Temperature

## Project Overview

This project implements a complete machine learning pipeline for predicting the permanent magnet (PM) temperature of a Permanent Magnet Synchronous Motor (PMSM) using sensor data. It includes both descriptive analytics (clustering to discover operating modes) and predictive analytics (regression models for temperature prediction).

## File Structure

```
code/
├── main.py                     # Main entry point - runs the entire pipeline
├── config.py                   # All configurable parameters (paths, hyperparameters, seeds)
├── requirements.txt            # Required Python libraries with versions
├── README.md                   # This file
├── src/
│   ├── __init__.py
│   ├── data_loading.py         # Data loading with error handling and quality inspection
│   ├── data_preprocessing.py   # Cleaning, feature engineering, train/test splitting
│   ├── clustering.py           # K-Means and Agglomerative clustering analysis
│   ├── models.py               # Ridge, KNN, and Random Forest regression models
│   └── evaluation.py           # Metrics computation, comparison tables, all visualizations
└── outputs/
    ├── figures/                # All generated plots (PNG)
    └── tables/                 # All generated tables (CSV)
```

## Required Libraries

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
```

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Ensure the dataset is placed at:
   ```
   ../dataset/pmsm_temperature/measures_v2.csv
   ```
   (relative to the `code/` directory)

3. Run the complete pipeline:
   ```bash
   python main.py
   ```

4. All results will be saved to `outputs/figures/` and `outputs/tables/`.

## Reproducing Key Results

Running `main.py` will automatically:
1. Load data and perform quality inspection
2. Generate EDA visualizations (correlation heatmap, target distribution, etc.)
3. Clean data and create engineered features
4. Split data by session (profile_id) to avoid temporal data leakage
5. Run K-Means and Agglomerative clustering analysis
6. Train and tune three regression models (Ridge, KNN, Random Forest)
7. Evaluate all models and generate comparison tables and plots

All figures and tables referenced in the report are generated automatically.

## Key Design Decisions

- **Session-level train/test split**: Data is split by `profile_id` rather than random rows to prevent temporal data leakage between highly correlated adjacent samples
- **Feature engineering**: Created 5 physically motivated derived features (current/voltage magnitudes, apparent power, temperature differentials)
- **Sampling**: The full dataset (1.33M rows) is sampled to ~50K rows stratified by profile_id, as allowed by the course for large datasets
- **Multicollinearity handling**: Dropped `torque` (r=0.996 with `i_q`) to avoid redundancy

## Output Files

### Figures
- `correlation_heatmap.png` - Feature correlation matrix
- `target_distribution.png` - PM temperature distribution
- `feature_boxplots.png` - Feature value distributions
- `top_features_scatter.png` - Top correlated features vs target
- `kmeans_elbow_silhouette.png` - K-Means k selection (elbow + silhouette)
- `kmeans_pca_clusters.png` - K-Means cluster visualization (PCA)
- `agglomerative_pca_clusters.png` - Agglomerative cluster visualization
- `prediction_scatter.png` - Predicted vs actual for all models
- `residual_analysis.png` - Residual distributions and patterns
- `feature_importance.png` - Random Forest feature importance
- `model_comparison_bar.png` - Model performance comparison bars
- `hyperparameter_tuning.png` - Hyperparameter sensitivity for all models
- `cluster_centers_heatmap.png` - Cluster center feature profiles
- `cluster_error_analysis.png` - Prediction error analysis by operating cluster

### Tables
- `feature_list.csv` - Final feature set
- `kmeans_cluster_centers.csv` - K-Means cluster centroids
- `agglomerative_comparison.csv` - Agglomerative linkage comparison
- `clustering_comparison.csv` - K-Means vs Agglomerative comparison
- `model_comparison.csv` - Regression model performance comparison
