"""
models.py - Supervised Learning Models for Temperature Prediction
==================================================================
Implements three regression models as required by the assignment:

  1. Ridge Regression (linear baseline)
     - Why: handles multicollinearity from correlated sensor features (stator
       temperatures, d/q components). L2 regularization prevents coefficient
       explosion. Serves as interpretable baseline.

  2. KNN Regressor (non-parametric, instance-based)
     - Why: captures local nonlinear patterns -- "similar operating conditions
       produce similar temperatures." No assumptions about functional form.
       Rich hyperparameter space (k, weights, distance metric).

  3. Random Forest Regressor (ensemble of decision trees)
     - Why: handles complex nonlinear interactions between features without
       explicit feature crossing. Robust to outliers, provides feature
       importance rankings. Strong performance on structured tabular data.

All three are scikit-learn models covered in the course (Weeks 3, 5, 6).
"""

import numpy as np
import time
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RIDGE_PARAM_GRID, KNN_PARAM_GRID, RF_PARAM_GRID,
    CV_FOLDS, RANDOM_SEED, KNN_SAMPLE_SIZE
)
from src.data_preprocessing import sample_data


def _make_cv(train_groups):
    """
    Build a GroupKFold cross-validator if group labels are provided,
    otherwise fall back to standard k-fold.

    Why GroupKFold?
      Even though the outer train/test split is session-level, vanilla k-fold
      inside GridSearchCV would still mix samples from the same profile_id
      across train/validation folds, causing within-tuning data leakage.
      GroupKFold guarantees no profile appears in both train and validation
      of any fold, making the entire pipeline session-aware end-to-end.
    """
    if train_groups is not None:
        return GroupKFold(n_splits=CV_FOLDS)
    return CV_FOLDS


def train_ridge_regression(X_train, y_train, X_test, y_test, train_groups=None):
    """
    Train Ridge Regression with group-aware cross-validated hyperparameter tuning.

    Ridge regression adds an L2 penalty (alpha * ||w||²) to ordinary least
    squares. This shrinks coefficients toward zero, reducing overfitting
    when features are correlated (e.g., stator_tooth and stator_winding
    have r > 0.85).

    The alpha parameter controls regularization strength:
      - Small alpha (~0.01): behaves like OLS, may overfit
      - Large alpha (~100): heavy shrinkage, may underfit

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Standardized feature matrices.
    y_train, y_test : np.ndarray
        Target vectors.
    train_groups : np.ndarray, optional
        Profile_id for each training sample. When provided, GroupKFold is used
        for CV so that no profile appears in both train and validation folds.

    Returns
    -------
    dict
        Model, predictions, best parameters, and CV results.
    """
    print("\n" + "-" * 50)
    print("MODEL 1: Ridge Regression")
    print("-" * 50)

    start_time = time.time()

    # GroupKFold prevents session leakage during hyperparameter tuning
    cv = _make_cv(train_groups)
    cv_label = "GroupKFold" if train_groups is not None else "KFold"
    print(f"  CV strategy: {cv_label} ({CV_FOLDS} folds)")

    # GridSearchCV to find optimal alpha
    ridge = Ridge(random_state=RANDOM_SEED)
    grid_search = GridSearchCV(
        ridge,
        RIDGE_PARAM_GRID,
        cv=cv,
        scoring="neg_mean_squared_error",
        return_train_score=True,
        n_jobs=1
    )
    grid_search.fit(X_train, y_train, groups=train_groups)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    train_time = time.time() - start_time

    # Report results
    print(f"  Best alpha: {grid_search.best_params_['alpha']}")
    print(f"  CV Mean MSE: {-grid_search.best_score_:.4f}")
    print(f"  Training time: {train_time:.1f}s")

    # Print all CV results for comparison
    print("\n  Alpha tuning results:")
    cv_results = grid_search.cv_results_
    for i, alpha in enumerate(RIDGE_PARAM_GRID["alpha"]):
        mean_score = -cv_results["mean_test_score"][i]
        std_score = cv_results["std_test_score"][i]
        print(f"    alpha={alpha:6.2f}: CV MSE = {mean_score:.4f} ± {std_score:.4f}")

    # Feature coefficients (interpretability)
    print(f"\n  Model coefficients (top 5 by magnitude):")
    coefs = np.abs(best_model.coef_)
    top_idx = np.argsort(coefs)[::-1][:5]
    for idx in top_idx:
        print(f"    Feature[{idx}]: coef = {best_model.coef_[idx]:.4f}")

    return {
        "name": "Ridge Regression",
        "model": best_model,
        "y_pred": y_pred,
        "best_params": grid_search.best_params_,
        "cv_results": grid_search.cv_results_,
        "train_time": train_time,
    }


def train_knn_regressor(X_train, y_train, X_test, y_test, train_groups=None):
    """
    Train KNN Regressor with cross-validated hyperparameter tuning.

    KNN predicts by averaging the target values of the k nearest training
    samples. Key hyperparameters:
      - n_neighbors (k): smaller k = more flexible, larger k = smoother
      - weights: 'uniform' treats all neighbors equally; 'distance' gives
        closer neighbors more influence (physically intuitive: more similar
        conditions should matter more)
      - metric: 'euclidean' (L2) or 'manhattan' (L1)

    Note: KNN uses a sampled subset of training data because its prediction
    time is O(n×d) per query -- impractical on 1M+ samples.

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Standardized feature matrices.
    y_train, y_test : np.ndarray
        Target vectors.

    Returns
    -------
    dict
        Model, predictions, best parameters, and CV results.
    """
    print("\n" + "-" * 50)
    print("MODEL 2: KNN Regressor")
    print("-" * 50)

    # Sample training data for computational feasibility (KNN GridSearch is O(n^2))
    # We must sample groups consistently with X/y to keep GroupKFold valid
    if train_groups is not None and len(X_train) > KNN_SAMPLE_SIZE:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_train), size=KNN_SAMPLE_SIZE, replace=False)
        X_train_s, y_train_s = X_train[idx], y_train[idx]
        groups_s = train_groups[idx]
    else:
        X_train_s, y_train_s = sample_data(X_train, y_train, KNN_SAMPLE_SIZE)
        groups_s = None
    print(f"  Using {len(X_train_s)} training samples (sampled from {len(X_train)})")

    start_time = time.time()

    cv = _make_cv(groups_s)
    cv_label = "GroupKFold" if groups_s is not None else "KFold"
    print(f"  CV strategy: {cv_label} ({CV_FOLDS} folds)")

    knn = KNeighborsRegressor(n_jobs=1)
    grid_search = GridSearchCV(
        knn,
        KNN_PARAM_GRID,
        cv=cv,
        scoring="neg_mean_squared_error",
        return_train_score=True,
        n_jobs=1
    )
    grid_search.fit(X_train_s, y_train_s, groups=groups_s)

    best_model = grid_search.best_estimator_

    # Predict on full test set for fair comparison with other models.
    # Test set is ~11K samples after session-level split + sampling,
    # which is manageable for KNN prediction.
    y_pred = best_model.predict(X_test)
    train_time = time.time() - start_time

    print(f"  Best params: {grid_search.best_params_}")
    print(f"  CV Mean MSE: {-grid_search.best_score_:.4f}")
    print(f"  Training time: {train_time:.1f}s")

    # Print tuning results for different k values
    print("\n  Hyperparameter tuning results (top 5):")
    cv_results = grid_search.cv_results_
    ranking = cv_results["rank_test_score"]
    for rank in range(1, min(6, len(ranking) + 1)):
        idx = np.where(ranking == rank)[0][0]
        params = cv_results["params"][idx]
        mean_score = -cv_results["mean_test_score"][idx]
        print(f"    Rank {rank}: {params} -> CV MSE = {mean_score:.4f}")

    return {
        "name": "KNN Regressor",
        "model": best_model,
        "y_pred": y_pred,
        "best_params": grid_search.best_params_,
        "cv_results": grid_search.cv_results_,
        "train_time": train_time,
    }


def train_random_forest(X_train, y_train, X_test, y_test, train_groups=None):
    """
    Train Random Forest Regressor with cross-validated hyperparameter tuning.

    Random Forest builds an ensemble of decision trees, each trained on a
    bootstrap sample with random feature subsets. This reduces overfitting
    compared to a single deep tree and captures nonlinear interactions.

    Key hyperparameters:
      - n_estimators: number of trees (more = better but slower)
      - max_depth: maximum tree depth (controls complexity)
      - min_samples_leaf: minimum samples per leaf (prevents overfitting)

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Standardized feature matrices.
    y_train, y_test : np.ndarray
        Target vectors.

    Returns
    -------
    dict
        Model, predictions, best parameters, CV results, and feature importances.
    """
    print("\n" + "-" * 50)
    print("MODEL 3: Random Forest Regressor")
    print("-" * 50)

    start_time = time.time()

    cv = _make_cv(train_groups)
    cv_label = "GroupKFold" if train_groups is not None else "KFold"
    print(f"  CV strategy: {cv_label} ({CV_FOLDS} folds)")

    rf = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1)
    grid_search = GridSearchCV(
        rf,
        RF_PARAM_GRID,
        cv=cv,
        scoring="neg_mean_squared_error",
        return_train_score=True,
        n_jobs=1
    )
    grid_search.fit(X_train, y_train, groups=train_groups)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    y_pred = best_model.predict(X_test)
    train_time = time.time() - start_time

    print(f"  Best params: {best_params}")
    print(f"  CV Mean MSE: {-grid_search.best_score_:.4f}")
    print(f"  Training time: {train_time:.1f}s")

    # Print tuning results
    print("\n  Hyperparameter tuning results (top 5):")
    cv_results = grid_search.cv_results_
    ranking = cv_results["rank_test_score"]
    for rank in range(1, min(6, len(ranking) + 1)):
        idx = np.where(ranking == rank)[0][0]
        params = cv_results["params"][idx]
        mean_score = -cv_results["mean_test_score"][idx]
        print(f"    Rank {rank}: {params} -> CV MSE = {mean_score:.4f}")

    # Feature importance
    importances = best_model.feature_importances_
    print(f"\n  Feature importances (descending):")
    sorted_idx = np.argsort(importances)[::-1]
    for idx in sorted_idx:
        print(f"    Feature[{idx}]: {importances[idx]:.4f}")

    return {
        "name": "Random Forest",
        "model": best_model,
        "y_pred": y_pred,
        "best_params": best_params,
        "cv_results": grid_search.cv_results_,
        "train_time": train_time,
        "feature_importances": importances,
    }


def train_all_models(X_train, y_train, X_test, y_test, train_groups=None):
    """
    Train all three regression models with group-aware CV (if groups provided).

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Standardized feature matrices.
    y_train, y_test : np.ndarray
        Target vectors.
    train_groups : np.ndarray, optional
        Profile_id for each training sample. Enables GroupKFold CV.

    Returns
    -------
    list of dict
        Results from each model.
    """
    print("\n" + "=" * 60)
    print("SUPERVISED MODEL TRAINING")
    print("=" * 60)

    results = []
    results.append(train_ridge_regression(X_train, y_train, X_test, y_test, train_groups))
    results.append(train_knn_regressor(X_train, y_train, X_test, y_test, train_groups))
    results.append(train_random_forest(X_train, y_train, X_test, y_test, train_groups))

    return results
