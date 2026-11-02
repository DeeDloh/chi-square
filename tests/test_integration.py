import json

from fuzzylib.clustering import cluster_numbers, export_result_csv, export_result_json
from fuzzylib.distance import pairwise_distance_matrix
from fuzzylib.generator import generate_chi2_numbers


def test_generation_distance_clustering_and_export(tmp_path):
    numbers = generate_chi2_numbers(
        count=100, k_min=2, k_max=40, seed=2026, spread="two_groups"
    )
    matrix = pairwise_distance_matrix(numbers, metric="alpha_l2")
    assert matrix.shape == (100, 100)

    result = cluster_numbers(
        numbers,
        method="kmedoids",
        n_clusters=2,
        metric="alpha_l2",
        random_state=2026,
        max_iter=20,
    )
    assert result.n_clusters == 2

    csv_path = tmp_path / "clusters.csv"
    json_path = tmp_path / "clusters.json"
    export_result_csv(result, csv_path)
    export_result_json(result, json_path)

    assert csv_path.exists()
    assert len(csv_path.read_text(encoding="utf-8-sig").splitlines()) == 101

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["n_clusters"] == 2
    assert len(payload["clusters"]) == 2
