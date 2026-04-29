# PMSM Motor Temperature Prediction

**BITMZ033 Machine Learning Final Assignment** — Spring 2026
Dr. Jianping Cai, City University of Macau

---

## 1. Project Overview

This project implements a **complete end-to-end machine learning pipeline** for predicting the permanent magnet (PM) temperature of a Permanent Magnet Synchronous Motor (PMSM) using sensor data from the [Kaggle Electric Motor Temperature dataset](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature).

The pipeline includes both:
- **Descriptive analytics** — clustering (K-Means + Agglomerative) to discover motor operating modes
- **Predictive analytics** — three regression models (Ridge, KNN, Random Forest) for `pm` temperature prediction

**Best model achieved:** Ridge Regression — R² = 0.893, RMSE = 6.36 °C, MAE = 4.92 °C

---

## 2. File Structure

```
code/
├── README.md                   # ← You are here
├── CODE_DOCUMENTATION.md       # In-depth design rationale (繁體中文)
├── FINAL_CONFIRMATION.md       # 15-item code freeze checklist
├── FEEDBACK_RESPONSE.md        # Response to peer review (GroupKFold etc.)
├── RESULTS_DATA.md             # All key metrics for the report
├── requirements.txt            # Python library versions
│
├── main.py                     # 🚀 Main entry point (run this)
├── config.py                   # All configurable parameters & seeds
├── pipeline_demo.ipynb         # Optional: Jupyter notebook with inline outputs
│
├── src/
│   ├── __init__.py
│   ├── data_loading.py         # Robust CSV loading + quality inspection
│   ├── data_preprocessing.py   # Cleaning + feature engineering + session split
│   ├── clustering.py           # K-Means and Agglomerative clustering
│   ├── models.py               # Ridge / KNN / Random Forest with GridSearchCV
│   └── evaluation.py           # All metrics, comparison tables, and plots
│
└── outputs/                    # Auto-generated when main.py is run
    ├── figures/                # 14 PNG plots (see §6 below)
    └── tables/                 # 9 CSV summary tables (see §6 below)
```

---

## 3. Required Libraries

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
```

Tested with Python 3.10. See `requirements.txt` for the exact list.

---

## 4. How to Run

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Place the dataset

The code expects the dataset CSV at:

```
../dataset/pmsm_temperature/measures_v2.csv
```

That is, **one level above the `code/` folder**. If your dataset is elsewhere, edit `DATA_PATH` in `config.py`.

The dataset is **not** included in this repository (as required by the assignment specification — submitting the raw dataset is forbidden). Download it from Kaggle if needed.

### Step 3 — Run the complete pipeline

You have **two ways** to run the code; both produce identical results:

#### Option A — Command line (recommended)

```bash
python main.py
```

#### Option B — Jupyter notebook (with inline output display)

```bash
jupyter notebook pipeline_demo.ipynb
```

Then click **Cell → Run All** in the menu.

### Step 4 — View results

All outputs are automatically saved to:

- `outputs/figures/` — 14 PNG plots
- `outputs/tables/` — 9 CSV tables

A best-model summary is also printed to the console at the end.

---

## 5. Expected Runtime & Output

| Environment | Approximate runtime |
|-------------|---------------------|
| 4 GB RAM, 1 CPU core (e.g. low-spec laptop) | ~30 minutes |
| 16 GB RAM, modern laptop                     | ~10 minutes |

Most of the time is spent on Random Forest GridSearchCV. Reduce `RF_PARAM_GRID` in `config.py` if a faster run is desired.

### Expected console output (excerpt)

```
[OK] Dataset loaded successfully: 1330816 rows x 13 columns
[OK] Sampled dataset: 49967 rows, 69 profiles preserved
Training sessions: 55 profiles, 38536 samples
Testing sessions:  14 profiles, 11431 samples

MODEL 1: Ridge Regression
  CV strategy: GroupKFold (5 folds)
  Best alpha: 0.01

MODEL 2: KNN Regressor
  CV strategy: GroupKFold (5 folds)
  Best params: {'metric': 'manhattan', 'n_neighbors': 9, 'weights': 'distance'}

MODEL 3: Random Forest Regressor
  CV strategy: GroupKFold (5 folds)
  Best params: {'max_depth': 20, 'min_samples_leaf': 10, 'n_estimators': 100}

  Best model: Ridge Regression
  R² = 0.8928
  RMSE = 6.3602 °C
```

---

## 6. Output Files Reference

### 6.1 Figures (14 PNG, in `outputs/figures/`)

| File | Description | Used in report |
|------|-------------|----------------|
| `correlation_heatmap.png` | Feature correlation matrix (15×15) | §2 Data Preparation |
| `target_distribution.png` | PM temperature distribution | §1 Problem Statement |
| `feature_boxplots.png` | Raw feature value distributions | §2 Data Preparation |
| `top_features_scatter.png` | Top-4 correlated features vs target | §2 Feature Selection |
| `kmeans_elbow_silhouette.png` | K-Means k selection (elbow + silhouette) | §3 Clustering |
| `kmeans_pca_clusters.png` | K-Means clusters in 2D (PCA) | §3 Clustering |
| `agglomerative_pca_clusters.png` | Agglomerative clusters in 2D | §3 Clustering |
| `cluster_centers_heatmap.png` | Cluster center feature profiles | §3 Cluster interpretation |
| `prediction_scatter.png` | Predicted vs actual for all 3 models | §4 Evaluation |
| `residual_analysis.png` | Residual distributions and patterns | §4 Evaluation |
| `feature_importance.png` | Random Forest feature importance | §4 Interpretability |
| `model_comparison_bar.png` | Model RMSE/MAE/R² comparison bars | §4 Comparison |
| `hyperparameter_tuning.png` | Per-model hyperparameter sensitivity | §4 Tuning |
| `cluster_error_analysis.png` | Prediction error by operating cluster | §4 Linkage analysis |

### 6.2 Tables (9 CSV, in `outputs/tables/`)

| File | Description |
|------|-------------|
| `feature_list.csv` | Final 15 features used for modeling |
| `kmeans_cluster_centers.csv` | K-Means cluster centroids (standardized scale) |
| `cluster_sizes.csv` | Per-cluster sample counts and percentages |
| `clustering_comparison.csv` | K-Means vs Agglomerative best results |
| `agglomerative_comparison.csv` | All 12 Agglomerative configurations |
| `model_comparison.csv` | Three regression models' test set metrics |
| `rf_feature_importance.csv` | Full RF feature importance ranking |
| `ridge_coefficients.csv` | Full Ridge coefficients (incl. abs values) |
| `split_summary.csv` | Sample counts, profile lists, train/test ratio |

---

## 7. Key Design Decisions

These choices are documented in detail in `CODE_DOCUMENTATION.md`. Highlights:

| Decision | Why it matters |
|----------|----------------|
| **Session-level train/test split** (`GroupShuffleSplit` by `profile_id`) | Prevents temporal data leakage — adjacent samples within a session are nearly identical; random splitting would inflate metrics |
| **GroupKFold inside GridSearchCV** | Avoids leakage *during* hyperparameter tuning — same logic, applied recursively |
| **Stratified sampling to ~50K rows** | The full 1.33M-row dataset triggers OOM on 4 GB machines; sampling preserves all 69 sessions proportionally. Allowed by course specification |
| **Fit `StandardScaler` on training only** | Prevents test set statistics from leaking into preprocessing |
| **Drop `torque`** (r = 0.996 with `i_q`) | Resolves multicollinearity; `i_q` is preferred as a direct electrical measurement |
| **Five engineered features** with physical justification | Each derives from motor physics (e.g. `current_magnitude = √(i_d² + i_q²)`, copper-loss ∝ I²R) |

---

## 8. Reproducibility

- **Random seed**: fixed at `42` everywhere (numpy, sklearn). See `config.py`.
- **Determinism**: results from re-running `main.py` are bit-identical.
- **Data version**: `measures_v2.csv` (Kaggle dataset version 2).
- **Code version**: see GitHub commit history.

---

## 9. Troubleshooting

| Problem | Solution |
|---------|----------|
| `FileNotFoundError: ../dataset/...` | Edit `DATA_PATH` in `config.py` to point to your CSV |
| `MemoryError` during model training | Lower `GLOBAL_SAMPLE_SIZE` in `config.py` (e.g. to 30000) |
| Run time too long | Reduce `RF_PARAM_GRID` combinations or set `n_estimators=[50]` only |
| ModuleNotFoundError: sklearn | Run `pip install -r requirements.txt` |
| Plots show garbled Chinese characters | Plot titles are in English by design — no font fix needed |

---

## 10. Author & Acknowledgments

Submitted for **BITMZ033 Machine Learning** (Spring 2026), supervised by Dr. Jianping Cai.

The dataset is sourced from Kaggle (Wilhelm Kirchgässner, *Electric Motor Temperature*).

For peer-review feedback that shaped the methodology (notably the GroupKFold improvement), see `FEEDBACK_RESPONSE.md`.
