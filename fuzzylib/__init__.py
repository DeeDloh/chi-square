"""Библиотека для работы с нечёткими величинами вида χ²."""

from fuzzylib.core import ALPHAS, FuzzyNumber, chi2, crisp, membership
from fuzzylib.compare import possibility, necessity, compare_numbers, compare_alpha
from fuzzylib.generator import generate_chi2_numbers
from fuzzylib.distance import (
    alpha_cut_distance,
    distance_matrix,
    fuzzy_distance,
    pairwise_distance_matrix,
)
from fuzzylib.clustering import (
    Cluster,
    ClusteringResult,
    cluster_numbers,
    hierarchical_clustering,
    k_medoids,
    silhouette_score,
)

__all__ = [
    "ALPHAS",
    "FuzzyNumber",
    "chi2",
    "crisp",
    "membership",
    "possibility",
    "necessity",
    "compare_numbers",
    "compare_alpha",
    "generate_chi2_numbers",
    "alpha_cut_distance",
    "distance_matrix",
    "fuzzy_distance",
    "pairwise_distance_matrix",
    "Cluster",
    "ClusteringResult",
    "cluster_numbers",
    "hierarchical_clustering",
    "k_medoids",
    "silhouette_score",
]
