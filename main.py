"""
main.py - PMSM Motor Temperature Prediction Pipeline
======================================================
BITMZ033 Machine Learning Final Assignment
Dataset: Electric Motor Temperature (Permanent Magnet Synchronous Motor)

This is the entry point for the entire ML pipeline. It orchestrates:
  1. Data loading and quality inspection
  2. Exploratory data analysis (EDA) visualizations
  3. Data cleaning and feature engineering
  4. Session-level train/test splitting
  5. Feature standardization
  6. Descriptive analytics (K-Means + Agglomerative Clustering)
  7. Predictive analytics (Ridge, KNN, Random Forest regression)
  8. Model evaluation, comparison, and visualization

Usage:
  python main.py

All outputs (figures, tables, metrics) are saved to the outputs/ directory.
The code is designed to run end-to-end without manual intervention.
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

# Suppress non-critical warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Ill-conditioned")

# Ensure reproducibility
np.random.seed(42)

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import (
    DATA_PATH, FIGURES_DIR, TABLES_DIR, RANDOM_SEED,
    TARGET_COL, CLUSTERING_SAMPLE_SIZE, GLOBAL_SAMPLE_SIZE
)
from src.data_loading import load_dataset, inspect_data_quality
from src.data_preprocessing import (
    clean_data, engineer_features, split_by_session,
    standardize_features, sample_data
)
from src.clustering import (
    run_kmeans_analysis, run_agglomerative_analysis, compare_clustering_methods
)
from src.models import train_all_models
from src.evaluation import (
    evaluate_all_models, plot_prediction_scatter, plot_residual_analysis,
    plot_feature_importance, plot_model_comparison_bar, plot_eda_visualizations,
    plot_hyperparameter_tuning, plot_cluster_error_analysis, plot_cluster_heatmap
)


def main():
    """Run the complete ML pipeline."""
    overall_start = time.time()

    print("=" * 70)
    print("  PMSM MOTOR TEMPERATURE PREDICTION PROJECT")
    print("  BITMZ033 Machine Learning Final Assignment")
    print("=" * 70)

    # Ensure output directories exist
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    # ================================================================
    # PHASE 1: DATA LOADING AND INSPECTION
    # ================================================================
    print(f"\n\n{'#' * 70}")
    print("# PHASE 1: DATA LOADING AND QUALITY INSPECTION")
    print(f"{'#' * 70}")

    # Load full dataset for quality inspection, then sample immediately
    df_raw = load_dataset(DATA_PATH)
    quality_summary = inspect_data_quality(df_raw)
    import gc

    # ================================================================
    # SAMPLING: reduce dataset for memory-constrained environments
    # ================================================================
    # The full dataset has ~1.33M rows. On machines with limited RAM
    # (e.g., 4GB), loading the full set causes OOM during model training.
    # We perform stratified sampling by profile_id to preserve the
    # distribution of operating sessions while reducing size.
    # This is explicitly allowed by the course: "If the dataset is too
    # large, sampling is allowed if you maintain the significant number
    # of examples in the sampled dataset."
    n_original_rows = len(df_raw)  # Keep for split_summary export
    print(f"\n[INFO] Sampling {GLOBAL_SAMPLE_SIZE} rows from {n_original_rows} "
          f"(stratified by profile_id)...")
    df_raw = df_raw.groupby("profile_id", group_keys=False).apply(
        lambda g: g.sample(
            n=min(len(g), max(50, int(GLOBAL_SAMPLE_SIZE * len(g) / n_original_rows))),
            random_state=RANDOM_SEED
        )
    ).reset_index(drop=True)
    gc.collect()
    n_sampled_rows = len(df_raw)
    n_total_profiles = df_raw["profile_id"].nunique()
    print(f"[OK] Sampled dataset: {n_sampled_rows} rows, "
          f"{n_total_profiles} profiles preserved")

    # ================================================================
    # PHASE 2: EXPLORATORY DATA ANALYSIS
    # ================================================================
    print(f"\n\n{'#' * 70}")
    print("# PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)")
    print(f"{'#' * 70}")

    # Generate EDA plots (on sampled data, distribution is preserved)
    plot_eda_visualizations(df_raw, TARGET_COL)

    # ================================================================
    # PHASE 3: DATA CLEANING AND FEATURE ENGINEERING
    # ================================================================
    print(f"\n\n{'#' * 70}")
    print("# PHASE 3: DATA CLEANING AND FEATURE ENGINEERING")
    print(f"{'#' * 70}")

    df_clean = clean_data(df_raw)
    df_features, profile_ids = engineer_features(df_clean)

    # ================================================================
    # PHASE 4: TRAIN/TEST SPLIT AND STANDARDIZATION
    # ================================================================
    print(f"\n\n{'#' * 70}")
    print("# PHASE 4: TRAIN/TEST SPLIT AND STANDARDIZATION")
    print(f"{'#' * 70}")

    X_train, X_test, y_train, y_test, feature_names, train_idx, test_idx, train_groups = \
        split_by_session(df_features, profile_ids)
    X_train_scaled, X_test_scaled, scaler = standardize_features(X_train, X_test)

    # Save feature names for reference
    pd.DataFrame({"feature": feature_names}).to_csv(
        os.path.join(TABLES_DIR, "feature_list.csv"), index=False)

    # ================================================================
    # PHASE 5: DESCRIPTIVE ANALYTICS (CLUSTERING)
    # ================================================================
    print(f"\n\n{'#' * 70}")
    print("# PHASE 5: DESCRIPTIVE ANALYTICS - CLUSTERING")
    print(f"{'#' * 70}")

    # Use a sampled subset for clustering (speed + visualization clarity)
    X_cluster, _ = sample_data(X_train_scaled, y_train, CLUSTERING_SAMPLE_SIZE)
    print(f"\nClustering on {len(X_cluster)} samples (sampled from {len(X_train_scaled)} training samples)")

    kmeans_results = run_kmeans_analysis(X_cluster, feature_names)
    agglom_results = run_agglomerative_analysis(X_cluster, feature_names)
    compare_clustering_methods(kmeans_results, agglom_results)

    # ================================================================
    # PHASE 6: PREDICTIVE ANALYTICS (REGRESSION MODELS)
    # ================================================================
    print(f"\n\n{'#' * 70}")
    print("# PHASE 6: PREDICTIVE ANALYTICS - REGRESSION MODELS")
    print(f"{'#' * 70}")

    model_results = train_all_models(X_train_scaled, y_train, X_test_scaled, y_test, train_groups)

    # ================================================================
    # PHASE 7: EVALUATION AND VISUALIZATION
    # ================================================================
    print(f"\n\n{'#' * 70}")
    print("# PHASE 7: EVALUATION AND VISUALIZATION")
    print(f"{'#' * 70}")

    comparison_df = evaluate_all_models(model_results, y_test)

    # Generate evaluation visualizations
    plot_prediction_scatter(model_results, y_test)
    plot_residual_analysis(model_results, y_test)
    plot_model_comparison_bar(comparison_df)

    # Plot feature importance from Random Forest
    rf_result = [r for r in model_results if r["name"] == "Random Forest"][0]
    if "feature_importances" in rf_result:
        plot_feature_importance(rf_result["feature_importances"], feature_names)
        # Auto-export full RF importance table for report writing
        rf_imp_df = pd.DataFrame({
            "feature": feature_names,
            "importance": rf_result["feature_importances"]
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        rf_imp_df.to_csv(os.path.join(TABLES_DIR, "rf_feature_importance.csv"), index=False)
        print("[SAVED] rf_feature_importance.csv")

    # Auto-export Ridge coefficient table
    ridge_result = [r for r in model_results if r["name"] == "Ridge Regression"][0]
    ridge_coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": ridge_result["model"].coef_,
        "abs_coefficient": np.abs(ridge_result["model"].coef_)
    }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    ridge_coef_df.to_csv(os.path.join(TABLES_DIR, "ridge_coefficients.csv"), index=False)
    print("[SAVED] ridge_coefficients.csv")

    # Auto-export split summary for reproducibility
    # Includes original/sampled row counts so the report can cite them directly
    split_summary = pd.DataFrame([{
        "n_original_rows": n_original_rows,
        "n_sampled_rows": n_sampled_rows,
        "n_train_samples": len(X_train_scaled),
        "n_test_samples": len(X_test_scaled),
        "n_total_profiles": n_total_profiles,
        "n_train_profiles": len(np.unique(train_groups)),
        "n_test_profiles": int(profile_ids.iloc[test_idx].nunique()),
        "train_test_ratio": f"{len(X_train_scaled)/(len(X_train_scaled)+len(X_test_scaled))*100:.1f}/"
                            f"{len(X_test_scaled)/(len(X_train_scaled)+len(X_test_scaled))*100:.1f}",
        "train_profiles": str(sorted(np.unique(train_groups).tolist())),
        "test_profiles": str(sorted(profile_ids.iloc[test_idx].unique().tolist())),
    }])
    split_summary.to_csv(os.path.join(TABLES_DIR, "split_summary.csv"), index=False)
    print("[SAVED] split_summary.csv")

    # Auto-export cluster size summary
    cluster_labels = kmeans_results["labels"]
    cluster_sizes = pd.DataFrame([{
        "cluster": int(c),
        "n_samples": int((cluster_labels == c).sum()),
        "percentage": f"{(cluster_labels == c).sum() / len(cluster_labels) * 100:.1f}%"
    } for c in range(kmeans_results["best_k"])])
    cluster_sizes.to_csv(os.path.join(TABLES_DIR, "cluster_sizes.csv"), index=False)
    print("[SAVED] cluster_sizes.csv")

    # Hyperparameter tuning visualization
    plot_hyperparameter_tuning(model_results)

    # Cluster center heatmap for physical interpretation
    plot_cluster_heatmap(kmeans_results["centers"], feature_names)

    # ================================================================
    # PHASE 8: DESCRIPTIVE-PREDICTIVE LINKAGE ANALYSIS
    # ================================================================
    # This connects clustering (descriptive) with regression (predictive):
    # Which operating conditions are harder to predict?
    print(f"\n\n{'#' * 70}")
    print("# PHASE 8: CLUSTER-PREDICTION LINKAGE ANALYSIS")
    print(f"{'#' * 70}")

    plot_cluster_error_analysis(
        model_results, X_test_scaled, y_test,
        kmeans_results["model"], feature_names
    )

    # ================================================================
    # SUMMARY
    # ================================================================
    total_time = time.time() - overall_start
    print(f"\n\n{'=' * 70}")
    print("  PIPELINE COMPLETE")
    print(f"{'=' * 70}")
    print(f"\nTotal execution time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print(f"\nOutputs saved to:")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Tables:  {TABLES_DIR}")

    # List all generated outputs
    print(f"\nGenerated figures:")
    for f in sorted(os.listdir(FIGURES_DIR)):
        if f.endswith(".png"):
            print(f"  - {f}")
    print(f"\nGenerated tables:")
    for f in sorted(os.listdir(TABLES_DIR)):
        if f.endswith(".csv"):
            print(f"  - {f}")

    # Print best model summary
    print(f"\n{'=' * 70}")
    print("  BEST MODEL SUMMARY")
    print(f"{'=' * 70}")
    best_idx = comparison_df["R²"].idxmax()
    best_model_name = comparison_df.loc[best_idx, "Model"]
    best_r2 = comparison_df.loc[best_idx, "R²"]
    best_rmse = comparison_df.loc[best_idx, "RMSE"]
    print(f"  Best model: {best_model_name}")
    print(f"  R² = {best_r2:.4f}")
    print(f"  RMSE = {best_rmse:.4f} °C")


if __name__ == "__main__":
    main()
