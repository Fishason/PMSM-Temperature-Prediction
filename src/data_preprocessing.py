"""
data_preprocessing.py - Data Cleaning, Feature Engineering, and Train/Test Split
==================================================================================
This module handles:
  1. Data cleaning (missing values, anomalies, inconsistencies)
  2. Feature engineering (creating physically meaningful derived features)
  3. Session-level train/test splitting (avoiding temporal data leakage)
  4. Feature standardization (fit on training data only)

Why session-level splitting?
  Samples within the same measurement session are temporally autocorrelated --
  adjacent time steps share similar temperatures. Random splitting would leak
  future information from the same session into training, inflating performance
  metrics. Splitting by profile_id ensures the model is tested on entirely
  unseen operating sessions, which is more realistic for deployment.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    TARGET_COL, COLS_TO_DROP, TEST_SIZE, RANDOM_SEED,
    CLUSTERING_SAMPLE_SIZE, KNN_SAMPLE_SIZE
)


def clean_data(df):
    """
    Clean the raw dataset by handling missing values, duplicates, and anomalies.

    For this particular dataset, no missing values or duplicates exist, but we
    still implement the checks programmatically (as required by the rubric) to
    make the pipeline robust if applied to updated data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset.
    """
    print("\n" + "=" * 60)
    print("DATA CLEANING")
    print("=" * 60)

    df_clean = df.copy()
    initial_rows = len(df_clean)

    # --- Step 1: Handle missing values ---
    # Strategy: For a time-series sensor dataset, forward-fill within each
    # session is physically appropriate (sensor readings change smoothly).
    # If still missing after ffill, use session mean as fallback.
    missing_before = df_clean.isnull().sum().sum()
    if missing_before > 0:
        print(f"[INFO] Found {missing_before} missing values. Applying forward-fill by session.")
        df_clean = df_clean.groupby("profile_id").apply(
            lambda g: g.ffill().bfill()
        ).reset_index(drop=True)
        missing_after = df_clean.isnull().sum().sum()
        print(f"[INFO] Missing values after imputation: {missing_after}")
    else:
        print("[OK] No missing values to handle.")

    # --- Step 2: Remove exact duplicate rows ---
    n_dup = df_clean.duplicated().sum()
    if n_dup > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"[INFO] Removed {n_dup} duplicate rows.")
    else:
        print("[OK] No duplicate rows found.")

    # --- Step 3: Handle anomalies ---
    # For PMSM data, negative i_d and negative motor_speed are physically valid
    # (field-weakening and reverse rotation), so we do NOT remove them.
    # We only check for physically impossible temperature values.
    temp_cols = ["pm", "stator_winding", "stator_tooth", "stator_yoke", "coolant", "ambient"]
    for col in temp_cols:
        # Motor temperatures below -40°C or above 200°C are physically unreasonable
        anomaly_mask = (df_clean[col] < -40) | (df_clean[col] > 200)
        n_anomaly = anomaly_mask.sum()
        if n_anomaly > 0:
            print(f"[INFO] Found {n_anomaly} anomalous values in '{col}'. Replacing with NaN and interpolating.")
            df_clean.loc[anomaly_mask, col] = np.nan
            df_clean[col] = df_clean.groupby("profile_id")[col].transform(
                lambda s: s.interpolate(method="linear").ffill().bfill()
            )
        else:
            print(f"[OK] No anomalies in '{col}'.")

    final_rows = len(df_clean)
    print(f"\nCleaning summary: {initial_rows} -> {final_rows} rows "
          f"({initial_rows - final_rows} removed)")

    return df_clean


def engineer_features(df):
    """
    Create physically meaningful derived features from raw sensor readings.

    Each new feature has a clear engineering justification:
    - Current/voltage magnitudes: the d/q components are projections in a
      rotating reference frame; the magnitude represents the true total value.
    - Apparent power: reflects electrical energy input, directly related to
      heat generation via I²R losses.
    - Mechanical power: speed × torque, represents useful output; the
      difference from electrical input approximates losses (which become heat).
    - Temperature differentials: drive heat transfer (Fourier's law).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.

    Returns
    -------
    pd.DataFrame
        Dataset with additional engineered features.
    """
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    df_eng = df.copy()

    # --- Feature 1: Current magnitude ---
    # Why: i_d and i_q are d/q-axis components of stator current in the
    # rotating frame. The magnitude |I| = sqrt(i_d² + i_q²) represents
    # total current, which determines copper losses (I²R) and thus heating.
    df_eng["current_magnitude"] = np.sqrt(df_eng["i_d"] ** 2 + df_eng["i_q"] ** 2)
    print("[+] Created 'current_magnitude' = sqrt(i_d² + i_q²)")

    # --- Feature 2: Voltage magnitude ---
    # Why: Similar to current, u_d and u_q are voltage components. The
    # magnitude represents total applied voltage.
    df_eng["voltage_magnitude"] = np.sqrt(df_eng["u_d"] ** 2 + df_eng["u_q"] ** 2)
    print("[+] Created 'voltage_magnitude' = sqrt(u_d² + u_q²)")

    # --- Feature 3: Apparent electrical power ---
    # Why: P = V × I approximates electrical input power. Higher power
    # input means more heat generation within the motor.
    df_eng["apparent_power"] = df_eng["voltage_magnitude"] * df_eng["current_magnitude"]
    print("[+] Created 'apparent_power' = voltage_magnitude × current_magnitude")

    # --- Feature 4: Stator-coolant temperature differential ---
    # Why: Heat transfer rate is proportional to temperature difference
    # (Newton's law of cooling). A larger differential means the stator
    # is hotter relative to the coolant, indicating heat accumulation
    # that will eventually reach the permanent magnet.
    df_eng["stator_coolant_diff"] = df_eng["stator_winding"] - df_eng["coolant"]
    print("[+] Created 'stator_coolant_diff' = stator_winding - coolant")

    # --- Feature 5: Ambient-coolant differential ---
    # Why: Indicates cooling system effectiveness. If coolant is much
    # hotter than ambient, cooling capacity is stressed.
    df_eng["coolant_ambient_diff"] = df_eng["coolant"] - df_eng["ambient"]
    print("[+] Created 'coolant_ambient_diff' = coolant - ambient")

    # --- Feature Selection: drop redundant columns ---
    # Why torque is dropped: torque and i_q have correlation r=0.996.
    # Keeping both adds no information but inflates dimensionality and
    # can destabilize linear models through multicollinearity.
    # Why profile_id is dropped: it's a session identifier, not a feature.
    cols_dropped = [c for c in COLS_TO_DROP if c in df_eng.columns]
    print(f"\n[INFO] Dropping redundant columns: {cols_dropped}")
    print("  - 'torque': r=0.996 with 'i_q' (near-perfect collinearity)")
    print("  - 'profile_id': session identifier, not a predictive feature")

    # Store profile_id before dropping for splitting purposes
    profile_ids = df_eng["profile_id"].copy()
    df_eng = df_eng.drop(columns=cols_dropped)

    # Print final feature list
    feature_cols = [c for c in df_eng.columns if c != TARGET_COL]
    print(f"\nFinal feature set ({len(feature_cols)} features):")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:2d}. {col}")
    print(f"Target variable: {TARGET_COL}")

    return df_eng, profile_ids


def split_by_session(df, profile_ids):
    """
    Split data into training and testing sets at the session (profile_id) level.

    Why session-level splitting instead of random splitting?
      Within a single measurement session, consecutive samples are separated
      by only 0.5 seconds (2 Hz sampling). Temperature changes smoothly over
      such short intervals, so adjacent samples are nearly identical. If we
      randomly split rows, the test set would contain samples whose temporal
      neighbors are in the training set -- the model would simply memorize
      local patterns rather than learning the underlying physics. Session-level
      splitting forces the model to generalize to entirely new operating sessions.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataset (without profile_id column).
    profile_ids : pd.Series
        The profile_id for each row.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        Training and testing feature matrices and target vectors.
    train_idx, test_idx : np.ndarray
        Original indices for tracing back to sessions.
    """
    print("\n" + "=" * 60)
    print("TRAIN/TEST SPLIT (Session-Level)")
    print("=" * 60)

    X = df.drop(columns=[TARGET_COL]).values
    y = df[TARGET_COL].values
    feature_names = [c for c in df.columns if c != TARGET_COL]

    # Use GroupShuffleSplit to split by profile_id groups
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(X, y, groups=profile_ids))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Report split details
    train_profiles = profile_ids.iloc[train_idx].unique()
    test_profiles = profile_ids.iloc[test_idx].unique()
    print(f"Training sessions: {len(train_profiles)} profiles, {len(X_train)} samples")
    print(f"Testing sessions:  {len(test_profiles)} profiles, {len(X_test)} samples")
    total = len(X_train) + len(X_test)
    print(f"Train/Test ratio: {len(X_train)/total*100:.1f}% / "
          f"{len(X_test)/total*100:.1f}%")
    print(f"Train profiles: {sorted(train_profiles)}")
    print(f"Test profiles:  {sorted(test_profiles)}")

    # Verify no session overlap (data leakage check)
    overlap = set(train_profiles) & set(test_profiles)
    if overlap:
        print(f"[ERROR] Session overlap detected: {overlap}")
    else:
        print("[OK] No session overlap between train and test sets.")

    # Return training group labels too — needed for GroupKFold during tuning
    train_groups = profile_ids.iloc[train_idx].values
    return X_train, X_test, y_train, y_test, feature_names, train_idx, test_idx, train_groups


def standardize_features(X_train, X_test):
    """
    Standardize features using StandardScaler fitted ONLY on training data.

    Why fit only on training data?
      Fitting the scaler on the entire dataset (including test) would leak
      test set statistics (mean, std) into the preprocessing step, giving
      the model indirect access to test data information. This violates the
      assumption that test data is "unseen."

    Why StandardScaler (z-score) instead of MinMaxScaler?
      - StandardScaler preserves the distribution shape and handles outliers
        better than MinMaxScaler (which compresses everything into [0,1]).
      - KNN and Ridge Regression both benefit from zero-mean, unit-variance features.
      - This is the primary scaling method taught in the course (Weeks 5, 7).

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Raw feature matrices.

    Returns
    -------
    X_train_scaled, X_test_scaled : np.ndarray
        Standardized feature matrices.
    scaler : StandardScaler
        The fitted scaler (for potential inverse transform later).
    """
    print("\n[INFO] Standardizing features (fit on train, transform train+test)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"  Train mean ≈ 0: {X_train_scaled.mean(axis=0).round(6)}")
    print(f"  Train std  ≈ 1: {X_train_scaled.std(axis=0).round(6)}")
    print("[OK] Standardization complete.")

    return X_train_scaled, X_test_scaled, scaler


def sample_data(X, y, n_samples, random_state=RANDOM_SEED):
    """
    Randomly sample a subset of data for computationally expensive algorithms.

    Why sampling is needed:
      The full dataset has ~1.33M samples. KNN's prediction time is O(n) per
      query (it must compute distances to all training points), making it
      impractical on the full set. Sampling preserves the data distribution
      while reducing computation time.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target vector.
    n_samples : int
        Number of samples to select.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X_sampled, y_sampled : np.ndarray
        Sampled data.
    """
    if n_samples >= len(X):
        return X, y

    rng = np.random.RandomState(random_state)
    indices = rng.choice(len(X), size=n_samples, replace=False)
    return X[indices], y[indices]
