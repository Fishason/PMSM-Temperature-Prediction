"""
clustering.py - Descriptive Analytics (Unsupervised Learning)
==============================================================
Implements clustering analysis to discover natural groupings in motor
operating conditions. This fulfills the "Descriptive Task" requirement.

Two clustering methods are applied (as taught in Weeks 7-8):
  1. K-Means: partitional clustering, fast, works well with standardized
     continuous features, easy to interpret cluster centers.
  2. Agglomerative Clustering: hierarchical approach, different linkage
     methods capture different cluster shapes.

The goal is to identify distinct motor operating modes (e.g., idle, low-load,
high-load, field-weakening) that have interpretable engineering meaning.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    KMEANS_K_RANGE, AGGLOM_N_CLUSTERS, AGGLOM_LINKAGES,
    RANDOM_SEED, FIGURES_DIR, TABLES_DIR, FIGURE_DPI
)


def run_kmeans_analysis(X, feature_names):
    """
    Apply K-Means clustering with systematic k selection.

    We evaluate k from 2 to 10 using two criteria:
      - Inertia (within-cluster sum of squares): look for the "elbow"
      - Silhouette Score: higher is better, measures cluster separation

    Parameters
    ----------
    X : np.ndarray
        Standardized feature matrix (sampled subset).
    feature_names : list
        Feature names for interpretation.

    Returns
    -------
    dict
        Results including best_k, labels, silhouette scores, and cluster centers.
    """
    print("\n" + "=" * 60)
    print("K-MEANS CLUSTERING ANALYSIS")
    print("=" * 60)

    inertias = []
    silhouette_scores = []

    for k in KMEANS_K_RANGE:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        sil = silhouette_score(X, labels, sample_size=min(10000, len(X)),
                               random_state=RANDOM_SEED)
        silhouette_scores.append(sil)
        print(f"  k={k:2d}: Inertia={kmeans.inertia_:12.0f}, Silhouette={sil:.4f}")

    # Find best k by silhouette score
    best_idx = np.argmax(silhouette_scores)
    best_k = list(KMEANS_K_RANGE)[best_idx]
    print(f"\n[RESULT] Best k = {best_k} (Silhouette Score = {silhouette_scores[best_idx]:.4f})")

    # Refit with best k
    best_kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_SEED, n_init=10)
    best_labels = best_kmeans.fit_predict(X)

    # --- Plot 1: Elbow plot + Silhouette score ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(list(KMEANS_K_RANGE), inertias, "bo-", linewidth=2)
    ax1.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax1.set_ylabel("Inertia (WCSS)", fontsize=12)
    ax1.set_title("K-Means Elbow Plot", fontsize=14)
    ax1.grid(True, alpha=0.3)

    ax2.plot(list(KMEANS_K_RANGE), silhouette_scores, "rs-", linewidth=2)
    ax2.axvline(x=best_k, color="green", linestyle="--", label=f"Best k={best_k}")
    ax2.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax2.set_ylabel("Silhouette Score", fontsize=12)
    ax2.set_title("K-Means Silhouette Score", fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "kmeans_elbow_silhouette.png"), dpi=FIGURE_DPI)
    plt.close()
    print("[SAVED] kmeans_elbow_silhouette.png")

    # --- Plot 2: PCA visualization of clusters ---
    _plot_cluster_pca(X, best_labels, best_k, "K-Means", "kmeans_pca_clusters.png")

    # --- Cluster center analysis ---
    centers_df = pd.DataFrame(best_kmeans.cluster_centers_, columns=feature_names)
    centers_df.index.name = "Cluster"
    print(f"\nCluster Centers (standardized scale):\n{centers_df.round(3).to_string()}")
    centers_df.round(3).to_csv(os.path.join(TABLES_DIR, "kmeans_cluster_centers.csv"))
    print("[SAVED] kmeans_cluster_centers.csv")

    # --- Per-cluster statistics ---
    _print_cluster_statistics(X, best_labels, feature_names, best_k)

    return {
        "best_k": best_k,
        "labels": best_labels,
        "inertias": inertias,
        "silhouette_scores": silhouette_scores,
        "centers": best_kmeans.cluster_centers_,
        "model": best_kmeans,
    }


def run_agglomerative_analysis(X, feature_names):
    """
    Apply Agglomerative (Hierarchical) Clustering with different linkage methods.

    Why compare linkage methods?
      - Ward: minimizes within-cluster variance, tends to create compact spherical
        clusters. Works best when clusters have similar sizes.
      - Complete: uses maximum inter-cluster distance, produces more compact clusters
        but is sensitive to outliers.
      - Average: uses mean inter-cluster distance, a balanced compromise.

    Parameters
    ----------
    X : np.ndarray
        Standardized feature matrix.
    feature_names : list
        Feature names for interpretation.

    Returns
    -------
    dict
        Results with best configuration and comparison table.
    """
    print("\n" + "=" * 60)
    print("AGGLOMERATIVE CLUSTERING ANALYSIS")
    print("=" * 60)

    results = []
    for linkage in AGGLOM_LINKAGES:
        for n in AGGLOM_N_CLUSTERS:
            agg = AgglomerativeClustering(n_clusters=n, linkage=linkage)
            labels = agg.fit_predict(X)
            sil = silhouette_score(X, labels, sample_size=min(10000, len(X)),
                                   random_state=RANDOM_SEED)
            results.append({
                "linkage": linkage,
                "n_clusters": n,
                "silhouette_score": sil,
                "labels": labels,
            })
            print(f"  linkage={linkage:8s}, n_clusters={n}: Silhouette={sil:.4f}")

    # Find best configuration
    results_df = pd.DataFrame([{k: v for k, v in r.items() if k != "labels"} for r in results])
    best_idx = results_df["silhouette_score"].idxmax()
    best_config = results[best_idx]
    print(f"\n[RESULT] Best: linkage={best_config['linkage']}, "
          f"n_clusters={best_config['n_clusters']}, "
          f"Silhouette={best_config['silhouette_score']:.4f}")

    # Save comparison table
    results_df.to_csv(os.path.join(TABLES_DIR, "agglomerative_comparison.csv"), index=False)
    print("[SAVED] agglomerative_comparison.csv")

    # PCA visualization of best result
    _plot_cluster_pca(X, best_config["labels"], best_config["n_clusters"],
                      f"Agglomerative ({best_config['linkage']})",
                      "agglomerative_pca_clusters.png")

    return {
        "best_linkage": best_config["linkage"],
        "best_n_clusters": best_config["n_clusters"],
        "best_silhouette": best_config["silhouette_score"],
        "labels": best_config["labels"],
        "comparison_df": results_df,
    }


def compare_clustering_methods(kmeans_results, agglom_results):
    """
    Compare K-Means and Agglomerative Clustering results side by side.

    Parameters
    ----------
    kmeans_results : dict
        Results from K-Means analysis.
    agglom_results : dict
        Results from Agglomerative analysis.
    """
    print("\n" + "=" * 60)
    print("CLUSTERING METHOD COMPARISON")
    print("=" * 60)

    comparison = pd.DataFrame([
        {
            "Method": "K-Means",
            "n_clusters": kmeans_results["best_k"],
            "Silhouette Score": kmeans_results["silhouette_scores"][
                kmeans_results["best_k"] - list(KMEANS_K_RANGE)[0]
            ],
        },
        {
            "Method": f"Agglomerative ({agglom_results['best_linkage']})",
            "n_clusters": agglom_results["best_n_clusters"],
            "Silhouette Score": agglom_results["best_silhouette"],
        },
    ])
    print(comparison.to_string(index=False))
    comparison.to_csv(os.path.join(TABLES_DIR, "clustering_comparison.csv"), index=False)
    print("[SAVED] clustering_comparison.csv")


def _plot_cluster_pca(X, labels, n_clusters, method_name, filename):
    """
    Visualize clusters using PCA projection to 2D.

    Why PCA for visualization?
      Our feature space is high-dimensional (15+ features). PCA finds the
      two directions of maximum variance, giving the best 2D summary of
      cluster separation. This is the standard approach taught in Week 10.
    """
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="tab10",
                         alpha=0.5, s=5, edgecolors="none")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)", fontsize=12)
    ax.set_title(f"{method_name} Clustering (k={n_clusters}) - PCA Projection", fontsize=14)
    plt.colorbar(scatter, ax=ax, label="Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=FIGURE_DPI)
    plt.close()
    print(f"[SAVED] {filename}")


def _print_cluster_statistics(X, labels, feature_names, n_clusters):
    """Print per-cluster sample counts and feature statistics."""
    print(f"\nCluster Size Distribution:")
    for i in range(n_clusters):
        n = (labels == i).sum()
        pct = n / len(labels) * 100
        print(f"  Cluster {i}: {n:6d} samples ({pct:.1f}%)")
