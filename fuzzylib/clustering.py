"""Алгоритмы кластеризации нечётких величин по матрице расстояний."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.spatial.distance import squareform

from fuzzylib.core import ALPHAS, FuzzyNumber
from fuzzylib.distance import DistanceMetric, pairwise_distance_matrix

ClusteringMethod = Literal["kmedoids", "hierarchical"]
LINKAGE_METHODS = ("single", "complete", "average", "weighted")

log = logging.getLogger("fuzzylib")


def _log_result(result: "ClusteringResult") -> "ClusteringResult":
    """Записывает итог кластеризации в журнал библиотеки."""
    log.info(
        "Кластеризация: метод %s, метрика %s, параметры %s, кластеров %d, силуэт %s",
        result.method, result.metric, result.parameters, result.n_clusters,
        "-" if result.silhouette_score is None else "%.4f" % result.silhouette_score,
    )
    for cluster in result.clusters:
        log.info("  Кластер %d: %d объектов, медоид %s",
                 cluster.cluster_id, cluster.size, cluster.medoid.name)
    return result


@dataclass
class Cluster:
    """Один кластер и его представитель-медоид."""

    cluster_id: int
    indices: tuple[int, ...]
    members: tuple[FuzzyNumber, ...]
    medoid_index: int
    medoid: FuzzyNumber

    @property
    def size(self) -> int:
        return len(self.indices)


@dataclass
class ClusteringResult:
    """Результат кластеризации, пригодный для GUI, тестов и экспорта."""

    labels: np.ndarray
    clusters: list[Cluster]
    method: str
    metric: str
    distance_matrix: np.ndarray = field(repr=False)
    silhouette_score: float | None
    inertia: float
    mean_intra_cluster_distance: float
    mean_inter_cluster_distance: float | None
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def n_clusters(self) -> int:
        return len(self.clusters)

    @property
    def medoids(self) -> tuple[FuzzyNumber, ...]:
        return tuple(cluster.medoid for cluster in self.clusters)

    @property
    def medoid_indices(self) -> tuple[int, ...]:
        return tuple(cluster.medoid_index for cluster in self.clusters)

    @property
    def quality_metrics(self) -> dict[str, float | None]:
        return {
            "silhouette": self.silhouette_score,
            "inertia": self.inertia,
            "mean_intra_cluster_distance": self.mean_intra_cluster_distance,
            "mean_inter_cluster_distance": self.mean_inter_cluster_distance,
        }


def _validate_distance_matrix(matrix: np.ndarray, n: int) -> np.ndarray:
    result = np.asarray(matrix, dtype=float)
    if result.shape != (n, n):
        raise ValueError(f"Матрица расстояний должна иметь размер {(n, n)}")
    if not np.all(np.isfinite(result)):
        raise ValueError("Матрица расстояний содержит NaN или бесконечность")
    if np.any(result < -1e-10):
        raise ValueError("Расстояния не могут быть отрицательными")
    if not np.allclose(result, result.T, atol=1e-8):
        raise ValueError("Матрица расстояний должна быть симметричной")
    if not np.allclose(np.diag(result), 0.0, atol=1e-8):
        raise ValueError("Диагональ матрицы расстояний должна состоять из нулей")
    return np.maximum(result, 0.0)


def _silhouette_from_matrix(matrix: np.ndarray, labels: np.ndarray) -> float | None:
    """Средний коэффициент силуэта для уже рассчитанной матрицы расстояний."""
    unique_labels = np.unique(labels)
    n = len(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= n:
        return None

    sample_scores = np.zeros(n, dtype=float)
    for index in range(n):
        own_label = labels[index]
        own_indices = np.flatnonzero(labels == own_label)
        own_indices = own_indices[own_indices != index]

        # Для кластера из одного объекта силуэт этого объекта принимается равным 0.
        if len(own_indices) == 0:
            sample_scores[index] = 0.0
            continue

        a_value = float(np.mean(matrix[index, own_indices]))
        b_value = min(
            float(np.mean(matrix[index, labels == other_label]))
            for other_label in unique_labels
            if other_label != own_label
        )
        denominator = max(a_value, b_value)
        sample_scores[index] = (b_value - a_value) / denominator if denominator > 0 else 0.0

    return float(np.mean(sample_scores))


def silhouette_score(
    numbers: Sequence[FuzzyNumber] | None = None,
    labels: Sequence[int] | np.ndarray | None = None,
    metric: DistanceMetric = "l2",
    distance_matrix: np.ndarray | None = None,
) -> float | None:
    """Вычисляет средний силуэт по набору или по готовой матрице расстояний.

    Возвращает None, когда силуэт математически не определён (один кластер
    или каждый объект оказался в отдельном кластере).
    """
    if labels is None:
        raise ValueError("Необходимо передать метки кластеров labels")
    label_array = np.asarray(labels, dtype=int)
    if label_array.ndim != 1:
        raise ValueError("labels должен быть одномерным массивом")

    if distance_matrix is None:
        if numbers is None:
            raise ValueError("Передайте numbers или готовую distance_matrix")
        if len(numbers) != len(label_array):
            raise ValueError("Количество объектов и меток должно совпадать")
        matrix = pairwise_distance_matrix(numbers, metric=metric)
    else:
        matrix = _validate_distance_matrix(distance_matrix, len(label_array))

    return _silhouette_from_matrix(matrix, label_array)


def _build_result(
    numbers: Sequence[FuzzyNumber],
    labels: Sequence[int] | np.ndarray,
    matrix: np.ndarray,
    method: str,
    metric: str,
    parameters: dict[str, Any] | None = None,
) -> ClusteringResult:
    labels_array = np.asarray(labels, dtype=int).copy()
    if labels_array.ndim != 1 or len(labels_array) != len(numbers):
        raise ValueError("Количество меток должно совпадать с количеством объектов")

    # Приводим номера кластеров к 0..K-1 в порядке первого появления.
    unique_labels = list(dict.fromkeys(labels_array.tolist()))
    remap = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
    labels_array = np.asarray([remap[label] for label in labels_array], dtype=int)

    clusters: list[Cluster] = []
    inertia = 0.0
    within_sum = 0.0
    within_pairs = 0

    for label in range(len(unique_labels)):
        indices_array = np.flatnonzero(labels_array == label)
        # Медоид минимизирует сумму расстояний до остальных членов своего кластера.
        submatrix = matrix[np.ix_(indices_array, indices_array)]
        local_sums = np.sum(submatrix, axis=1)
        medoid_local_position = int(np.argmin(local_sums))
        medoid_index = int(indices_array[medoid_local_position])
        inertia += float(local_sums[medoid_local_position])

        if len(indices_array) > 1:
            upper = submatrix[np.triu_indices(len(indices_array), k=1)]
            within_sum += float(np.sum(upper))
            within_pairs += len(upper)

        clusters.append(
            Cluster(
                cluster_id=label + 1,
                indices=tuple(int(index) for index in indices_array),
                members=tuple(numbers[int(index)] for index in indices_array),
                medoid_index=medoid_index,
                medoid=numbers[medoid_index],
            )
        )

    medoid_indices = [cluster.medoid_index for cluster in clusters]
    if len(medoid_indices) > 1:
        medoid_distances = matrix[np.ix_(medoid_indices, medoid_indices)]
        between = medoid_distances[np.triu_indices(len(medoid_indices), k=1)]
        mean_inter = float(np.mean(between)) if len(between) else None
    else:
        mean_inter = None

    mean_intra = within_sum / within_pairs if within_pairs else 0.0
    score = _silhouette_from_matrix(matrix, labels_array)

    return ClusteringResult(
        labels=labels_array,
        clusters=clusters,
        method=method,
        metric=metric,
        distance_matrix=matrix,
        silhouette_score=score,
        inertia=float(inertia),
        mean_intra_cluster_distance=float(mean_intra),
        mean_inter_cluster_distance=mean_inter,
        parameters=dict(parameters or {}),
    )


def _initial_medoids(matrix: np.ndarray, n_clusters: int, rng: np.random.Generator) -> list[int]:
    """Инициализация, похожая на k-means++ (вероятность пропорциональна d²)."""
    n = matrix.shape[0]
    medoids = [int(rng.integers(n))]
    closest = matrix[:, medoids[0]] ** 2

    while len(medoids) < n_clusters:
        weights = closest.copy()
        weights[medoids] = 0.0
        total = float(np.sum(weights))
        if total <= 0.0:
            candidates = np.setdiff1d(np.arange(n), np.asarray(medoids), assume_unique=False)
            candidate = int(rng.choice(candidates))
        else:
            candidate = int(rng.choice(n, p=weights / total))
        medoids.append(candidate)
        closest = np.minimum(closest, matrix[:, candidate] ** 2)

    return medoids


def _pam(matrix: np.ndarray, n_clusters: int, random_state: int | None, max_iter: int) -> tuple[np.ndarray, list[int]]:
    """PAM (Partitioning Around Medoids) с поиском улучшающих замен."""
    n = matrix.shape[0]
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or not 2 <= n_clusters < n:
        raise ValueError("Число кластеров должно быть целым числом от 2 до N-1")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter должно быть положительным")

    rng = np.random.default_rng(random_state)
    medoids = _initial_medoids(matrix, n_clusters, rng)

    for _ in range(max_iter):
        distances_to_medoids = matrix[:, medoids]
        nearest_order = np.argsort(distances_to_medoids, axis=1)
        nearest_positions = nearest_order[:, 0]
        nearest_distances = distances_to_medoids[np.arange(n), nearest_positions]
        second_distances = distances_to_medoids[np.arange(n), nearest_order[:, 1]]
        current_cost = float(np.sum(nearest_distances))

        medoid_set = set(medoids)
        best_cost = current_cost
        best_swap: tuple[int, int] | None = None

        for medoid_position in range(n_clusters):
            # Если текущий ближайший медоид удаляется, используем второй ближайший.
            base_distances = np.where(
                nearest_positions == medoid_position,
                second_distances,
                nearest_distances,
            )
            for candidate in range(n):
                if candidate in medoid_set:
                    continue
                candidate_cost = float(np.sum(np.minimum(base_distances, matrix[:, candidate])))
                if candidate_cost < best_cost - 1e-10:
                    best_cost = candidate_cost
                    best_swap = (medoid_position, candidate)

        if best_swap is None:
            break
        medoid_position, candidate = best_swap
        medoids[medoid_position] = candidate

    final_distances = matrix[:, medoids]
    labels = np.argmin(final_distances, axis=1)
    # При совпадающих объектах возможны нулевые расстояния до нескольких
    # медоидов. Закрепляем каждый сам медоид за своим кластером, чтобы
    # запрошенные K кластеров не схлопывались из-за ничьей в argmin.
    for medoid_position, medoid_index in enumerate(medoids):
        labels[medoid_index] = medoid_position
    return labels.astype(int), medoids


def k_medoids(
    numbers: Sequence[FuzzyNumber],
    n_clusters: int,
    metric: DistanceMetric = "l2",
    random_state: int | None = 42,
    max_iter: int = 100,
    distance_matrix: np.ndarray | None = None,
) -> ClusteringResult:
    """Кластеризация K-Medoids (PAM) с заданным числом кластеров."""
    items = list(numbers)
    if len(items) < 3:
        raise ValueError("Для кластеризации требуется не менее трёх объектов")
    matrix = (
        pairwise_distance_matrix(items, metric=metric)
        if distance_matrix is None
        else _validate_distance_matrix(distance_matrix, len(items))
    )
    labels, _ = _pam(matrix, n_clusters, random_state, max_iter)
    result = _build_result(
        items,
        labels,
        matrix,
        method="kmedoids",
        metric=metric,
        parameters={
            "n_clusters": n_clusters,
            "random_state": random_state,
            "max_iter": max_iter,
            "initialization": "k-medoids++",
        },
    )
    return _log_result(result)


def _hierarchical_linkage(matrix: np.ndarray, linkage_method: str) -> np.ndarray:
    if linkage_method not in LINKAGE_METHODS:
        raise ValueError(
            f"Недопустимый метод связи {linkage_method!r}. "
            f"Допустимые: {', '.join(LINKAGE_METHODS)}"
        )
    condensed = squareform(matrix, checks=False)
    return linkage(condensed, method=linkage_method)


def hierarchical_clustering(
    numbers: Sequence[FuzzyNumber],
    n_clusters: int | None = 4,
    metric: DistanceMetric = "l2",
    linkage_method: str = "average",
    distance_threshold: float | None = None,
    distance_matrix: np.ndarray | None = None,
) -> ClusteringResult:
    """Агломеративная иерархическая кластеризация.

    Нужно передать ровно один критерий остановки: ``n_clusters`` или
    ``distance_threshold``. При пороге число кластеров определяется автоматически.
    """
    items = list(numbers)
    if len(items) < 3:
        raise ValueError("Для кластеризации требуется не менее трёх объектов")
    if (n_clusters is None) == (distance_threshold is None):
        raise ValueError("Укажите либо n_clusters, либо distance_threshold")

    matrix = (
        pairwise_distance_matrix(items, metric=metric)
        if distance_matrix is None
        else _validate_distance_matrix(distance_matrix, len(items))
    )
    tree = _hierarchical_linkage(matrix, linkage_method)

    if distance_threshold is not None:
        if not np.isfinite(float(distance_threshold)) or distance_threshold < 0:
            raise ValueError("Порог расстояния должен быть конечным неотрицательным числом")
        raw_labels = fcluster(tree, t=float(distance_threshold), criterion="distance")
        parameters = {"distance_threshold": float(distance_threshold), "linkage_method": linkage_method}
    else:
        if (
            n_clusters is None
            or isinstance(n_clusters, bool)
            or not isinstance(n_clusters, int)
            or not 2 <= n_clusters < len(items)
        ):
            raise ValueError("Число кластеров должно быть целым числом от 2 до N-1")
        raw_labels = cut_tree(tree, n_clusters=[n_clusters]).reshape(-1)
        parameters = {"n_clusters": n_clusters, "linkage_method": linkage_method}

    return _log_result(_build_result(
        items,
        raw_labels,
        matrix,
        method="hierarchical",
        metric=metric,
        parameters=parameters,
    ))


def cluster_numbers(
    numbers: Sequence[FuzzyNumber],
    method: ClusteringMethod = "kmedoids",
    n_clusters: int | None = 4,
    metric: DistanceMetric = "l2",
    distance_threshold: float | None = None,
    auto_k: bool = False,
    max_clusters: int = 10,
    random_state: int | None = 42,
    max_iter: int = 100,
    linkage_method: str = "average",
) -> ClusteringResult:
    """Единая точка входа для кластеризации по числу, порогу или силуэту.

    Режимы:
        * фиксированное число кластеров: ``n_clusters``;
        * критерий расстояния: ``distance_threshold`` (только иерархический);
        * автоматический подбор: ``auto_k=True`` и максимум ``max_clusters``.
    """
    items = list(numbers)
    if len(items) < 3:
        raise ValueError("Для кластеризации требуется не менее трёх объектов")
    if method not in ("kmedoids", "hierarchical"):
        raise ValueError("method должен быть 'kmedoids' или 'hierarchical'")
    if auto_k and distance_threshold is not None:
        raise ValueError("Нельзя одновременно использовать auto_k и distance_threshold")
    if distance_threshold is not None and method != "hierarchical":
        raise ValueError("Критерий порога расстояния доступен для hierarchical")

    matrix = pairwise_distance_matrix(items, metric=metric)

    if distance_threshold is not None:
        return hierarchical_clustering(
            items,
            n_clusters=None,
            metric=metric,
            linkage_method=linkage_method,
            distance_threshold=distance_threshold,
            distance_matrix=matrix,
        )

    if not auto_k:
        if n_clusters is None:
            raise ValueError("Для фиксированного режима необходимо указать n_clusters")
        if method == "kmedoids":
            return k_medoids(
                items,
                n_clusters=n_clusters,
                metric=metric,
                random_state=random_state,
                max_iter=max_iter,
                distance_matrix=matrix,
            )
        return hierarchical_clustering(
            items,
            n_clusters=n_clusters,
            metric=metric,
            linkage_method=linkage_method,
            distance_matrix=matrix,
        )

    if isinstance(max_clusters, bool) or not isinstance(max_clusters, int) or max_clusters < 2:
        raise ValueError("max_clusters должно быть целым числом не меньше 2")
    upper_k = min(max_clusters, len(items) - 1)
    if upper_k < 2:
        raise ValueError("Недостаточно объектов для автоматического подбора числа кластеров")

    tree = _hierarchical_linkage(matrix, linkage_method) if method == "hierarchical" else None
    best_result: ClusteringResult | None = None
    best_score = -float("inf")

    for candidate_k in range(2, upper_k + 1):
        if method == "kmedoids":
            labels, _ = _pam(matrix, candidate_k, random_state, max_iter)
        else:
            assert tree is not None
            labels = cut_tree(tree, n_clusters=[candidate_k]).reshape(-1)

        score = _silhouette_from_matrix(matrix, np.asarray(labels, dtype=int))
        if score is None:
            continue
        # При равном силуэте оставляем меньшее число кластеров.
        if score > best_score + 1e-12:
            best_score = score
            best_result = _build_result(
                items,
                labels,
                matrix,
                method=method,
                metric=metric,
                parameters={
                    "auto_k": True,
                    "selected_k": candidate_k,
                    "max_clusters": max_clusters,
                    "linkage_method": linkage_method if method == "hierarchical" else None,
                    "random_state": random_state if method == "kmedoids" else None,
                    "max_iter": max_iter if method == "kmedoids" else None,
                    "selection_criterion": "maximum silhouette",
                },
            )

    if best_result is None:
        raise RuntimeError("Не удалось подобрать число кластеров по коэффициенту силуэта")
    return _log_result(best_result)


def export_result_csv(result: ClusteringResult, path: str | Path) -> None:
    """Экспортирует принадлежность объектов к кластерам в CSV."""
    medoid_indices = set(result.medoid_indices)
    with Path(path).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(("index", "cluster", "name", "k", "defuzzified", "is_medoid"))
        for cluster in result.clusters:
            for index, number in zip(cluster.indices, cluster.members):
                writer.writerow(
                    (
                        index + 1,
                        cluster.cluster_id,
                        number.name,
                        number.k,
                        number.defuzzify(),
                        index in medoid_indices,
                    )
                )


def export_result_json(result: ClusteringResult, path: str | Path) -> None:
    """Экспортирует кластеризацию, представителей и α-срезы в JSON."""
    payload = {
        "method": result.method,
        "metric": result.metric,
        "n_clusters": result.n_clusters,
        "parameters": result.parameters,
        "quality": result.quality_metrics,
        "alphas": list(ALPHAS),
        "clusters": [
            {
                "cluster_id": cluster.cluster_id,
                "size": cluster.size,
                "medoid_index": cluster.medoid_index + 1,
                "medoid_name": cluster.medoid.name,
                "members": [
                    {
                        "index": index + 1,
                        "name": number.name,
                        "k": number.k,
                        "defuzzified": number.defuzzify(),
                        "lefts": list(number.lefts),
                        "rights": list(number.rights),
                    }
                    for index, number in zip(cluster.indices, cluster.members)
                ],
            }
            for cluster in result.clusters
        ],
    }
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
