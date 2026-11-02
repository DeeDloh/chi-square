"""Демонстрация генерации, кластеризации и экспорта результатов.

Запуск из корня проекта:
    python -m examples.demo_clustering

Пример с автоматическим подбором числа кластеров:
    python -m examples.demo_clustering --selection auto --method hierarchical
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fuzzylib.clustering import cluster_numbers, export_result_csv, export_result_json
from fuzzylib.distance import pairwise_distance_matrix
from fuzzylib.generator import SPREAD_MODES, generate_chi2_numbers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Демонстрация кластеризации нечётких величин χ²")
    parser.add_argument("--count", type=int, default=150, help="Количество объектов: 100–300")
    parser.add_argument("--k-min", type=float, default=2.0, help="Минимальное значение k")
    parser.add_argument("--k-max", type=float, default=40.0, help="Максимальное значение k")
    parser.add_argument("--seed", type=int, default=42, help="Seed генератора случайных чисел")
    parser.add_argument("--spread", choices=SPREAD_MODES, default="two_groups", help="Режим разброса k")
    parser.add_argument(
        "--method", choices=("kmedoids", "hierarchical"), default="kmedoids", help="Алгоритм"
    )
    parser.add_argument(
        "--metric",
        choices=("l1", "l2", "alpha_l1", "alpha_l2", "hamming"),
        default="alpha_l2",
        help="Метрика расстояния",
    )
    parser.add_argument(
        "--selection",
        choices=("fixed", "auto", "threshold"),
        default="fixed",
        help="Критерий формирования кластеров",
    )
    parser.add_argument("--clusters", type=int, default=2, help="Число кластеров для fixed")
    parser.add_argument("--max-clusters", type=int, default=10, help="Максимум кластеров для auto")
    parser.add_argument("--threshold", type=float, default=2.5, help="Порог для threshold")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Каталог экспорта")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    numbers = generate_chi2_numbers(
        count=args.count,
        k_min=args.k_min,
        k_max=args.k_max,
        seed=args.seed,
        spread=args.spread,
    )
    matrix = pairwise_distance_matrix(numbers, metric=args.metric)

    options = {
        "numbers": numbers,
        "method": "hierarchical" if args.selection == "threshold" else args.method,
        "metric": args.metric,
        "random_state": args.seed,
    }
    if args.selection == "fixed":
        options["n_clusters"] = args.clusters
    elif args.selection == "auto":
        options["auto_k"] = True
        options["max_clusters"] = args.max_clusters
    else:
        options["n_clusters"] = None
        options["distance_threshold"] = args.threshold

    result = cluster_numbers(**options)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "clusters.csv"
    json_path = args.output_dir / "clusters.json"
    export_result_csv(result, csv_path)
    export_result_json(result, json_path)

    print("Генерация и кластеризация завершены")
    print(f"Количество объектов: {len(numbers)}")
    print(f"Матрица расстояний: {matrix.shape[0]} x {matrix.shape[1]}")
    print(f"Метод: {result.method}; метрика: {result.metric}")
    print(f"Количество кластеров: {result.n_clusters}")
    print(f"Коэффициент силуэта: {result.silhouette_score}")
    print(f"Инерция: {result.inertia:.4f}")
    for cluster in result.clusters:
        print(
            f"Кластер {cluster.cluster_id}: размер {cluster.size}; "
            f"медоид {cluster.medoid.name}"
        )
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
