import numpy as np
import pytest

from fuzzylib.clustering import (
    cluster_numbers,
    hierarchical_clustering,
    k_medoids,
    silhouette_score,
)
from fuzzylib.distance import pairwise_distance_matrix
from fuzzylib.generator import generate_chi2_numbers


@pytest.fixture(scope="module")
def sample():
    return generate_chi2_numbers(
        count=100, k_min=2, k_max=50, seed=17, spread="two_groups"
    )


def test_k_medoids_returns_expected_structure(sample):
    result = k_medoids(sample, n_clusters=2, metric="alpha_l2", random_state=7, max_iter=20)
    assert result.n_clusters == 2
    assert len(result.labels) == len(sample)
    assert sum(cluster.size for cluster in result.clusters) == len(sample)
    assert len(result.medoids) == 2
    assert result.inertia >= 0
    assert result.silhouette_score is not None


def test_hierarchical_fixed_cluster_count(sample):
    result = hierarchical_clustering(
        sample, n_clusters=2, metric="alpha_l2", linkage_method="average"
    )
    assert result.n_clusters == 2
    assert sum(cluster.size for cluster in result.clusters) == 100


def test_hierarchical_distance_threshold(sample):
    matrix = pairwise_distance_matrix(sample[:20], metric="alpha_l2")
    result = hierarchical_clustering(
        sample[:20],
        n_clusters=None,
        metric="alpha_l2",
        distance_threshold=2.0,
        distance_matrix=matrix,
    )
    assert 1 <= result.n_clusters <= 20


def test_auto_k_uses_silhouette(sample):
    result = cluster_numbers(
        sample,
        method="hierarchical",
        auto_k=True,
        max_clusters=4,
        metric="alpha_l2",
    )
    assert 2 <= result.n_clusters <= 4
    assert result.silhouette_score is not None
    assert result.parameters["selection_criterion"] == "maximum silhouette"


def test_silhouette_function_accepts_matrix(sample):
    matrix = pairwise_distance_matrix(sample[:10], metric="alpha_l2")
    labels = np.array([0] * 5 + [1] * 5)
    score = silhouette_score(labels=labels, distance_matrix=matrix)
    assert score is not None
    assert -1 <= score <= 1


def test_invalid_cluster_counts_are_rejected(sample):
    with pytest.raises(ValueError):
        k_medoids(sample[:10], n_clusters=10, metric="alpha_l2")
    with pytest.raises(ValueError):
        hierarchical_clustering(sample[:10], n_clusters=1, metric="alpha_l2")
    with pytest.raises(ValueError):
        hierarchical_clustering(
            sample[:10], n_clusters=3, distance_threshold=1.0, metric="alpha_l2"
        )


def test_k_medoids_keeps_requested_clusters_for_identical_objects():
    identical = generate_chi2_numbers(count=100, k_min=5, k_max=5, seed=1)
    result = k_medoids(identical, n_clusters=3, metric="alpha_l2", random_state=1)
    assert result.n_clusters == 3
    assert all(cluster.size >= 1 for cluster in result.clusters)


def test_auto_kmedoids_uses_silhouette(sample):
    result = cluster_numbers(
        sample,
        method="kmedoids",
        auto_k=True,
        max_clusters=3,
        metric="alpha_l2",
        random_state=4,
        max_iter=20,
    )
    assert 2 <= result.n_clusters <= 3
    assert result.silhouette_score is not None


@pytest.mark.parametrize("count", [100, 200, 300])
@pytest.mark.parametrize("mode", ["fixed", "threshold", "auto"])
def test_clustering_is_a_partition_of_all_generated_numbers(count, mode):
    numbers = generate_chi2_numbers(count=count, seed=42, spread="two_groups")
    options = {"fixed": dict(method="kmedoids", n_clusters=4),
               "threshold": dict(method="hierarchical", distance_threshold=2.5),
               "auto": dict(method="hierarchical", auto_k=True, max_clusters=4)}[mode]
    result = cluster_numbers(numbers, metric="alpha_l2", **options)
    indices = [index for cluster in result.clusters for index in cluster.indices]
    assert sorted(indices) == list(range(count))
    for cluster in result.clusters:
        for index, member in zip(cluster.indices, cluster.members):
            assert member is numbers[index]
            assert result.labels[index] == cluster.cluster_id - 1
    if mode == "fixed":
        assert result.n_clusters == 4
