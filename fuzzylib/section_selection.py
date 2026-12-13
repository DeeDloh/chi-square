"""Принадлежность величин по нормированному среднему концов α-среза."""

from dataclasses import dataclass
import logging
import math
import operator

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

from fuzzylib.core import FuzzyNumber
from fuzzylib.sections import SectionFeatures, alpha_cut_features, positive_alpha

COMPARISONS = {">": operator.gt, ">=": operator.ge, "<=": operator.le, "<": operator.lt}


def _geometric_mean(a, b):
    if a == b:
        return a
    product = a*b
    return math.sqrt(product) if 0 < product < math.inf else math.sqrt(a)*math.sqrt(b)


@dataclass(frozen=True)
class SectionSelection:
    numbers: tuple[FuzzyNumber, ...]
    alpha: float
    sections: tuple[SectionFeatures, ...]
    means: tuple[float, ...]
    values: tuple[float, ...]
    indices: tuple[int, ...]
    mean: str
    comparison: str
    threshold: float


def select_by_section_mean(numbers, alpha, mean="arithmetic", comparison=">", threshold=.5):
    """s=(a+b)/2 или √(a·b); ν=s/max_A(s); P и ν лежат в [0,1].

    Максимум берётся по всему A до отбора. Если все s равны нулю, ν=0.
    comparison='all' оставляет все величины, но вычисляет их срезы, s и ν.
    """
    if mean not in ("arithmetic", "geometric"):
        raise ValueError("Выберите среднее арифметическое или геометрическое")
    if comparison not in (*COMPARISONS, "all"):
        raise ValueError("Выберите сравнение >, ≥, ≤, < или «Без отбора»")
    try:
        threshold = float(threshold) if comparison != "all" else 0.0
    except (ValueError, TypeError, OverflowError):
        raise ValueError("P должен быть числом от 0 до 1") from None
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("P должен быть конечным числом от 0 до 1")
    numbers = tuple(numbers)
    alpha = positive_alpha(alpha)
    sections = alpha_cut_features(numbers, alpha)
    if any(s.left < 0 or s.right < 0 for s in sections):
        raise ValueError("Для нормировки ν нужны неотрицательные a и b")
    means = tuple(s.midpoint if mean == "arithmetic" else _geometric_mean(s.left, s.right)
                   for s in sections)
    maximum = max(means, default=0.0)
    values = tuple(value/maximum if maximum else 0.0 for value in means)
    indices = tuple(i for i, value in enumerate(values)
                    if comparison == "all" or COMPARISONS[comparison](value, threshold))
    logging.getLogger("fuzzylib").info("Отбор по среднему: α=%g, %s, ν %s %g; выбрано %d из %d",
                                      alpha, mean, comparison, threshold, len(indices), len(numbers))
    return SectionSelection(numbers, alpha, sections, means, values, indices, mean, comparison, threshold)


def cluster_section_points(selection: SectionSelection, n_clusters: int = 3) -> dict[int, int]:
    """Кластеры выбранных точек (ν, b−a), с исходными индексами и номерами с 1.

    Используются евклидовы расстояния в координатах графика и средняя связь.
    Нормировка ν не меняется: исключённые точки не участвуют в кластеризации.
    """
    indices = selection.indices
    if len(indices) < 2:
        raise ValueError("Условию P должны удовлетворять хотя бы 2 точки")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or not 2 <= n_clusters <= len(indices):
        raise ValueError(f"Количество кластеров — целое число от 2 до {len(indices)} выбранных точек")
    points = np.array([(selection.values[i], selection.sections[i].length) for i in indices])
    labels = cut_tree(linkage(points, method="average", metric="euclidean"), n_clusters=[n_clusters]).ravel()
    result = {i: int(label)+1 for i, label in zip(indices, labels)}
    logging.getLogger("fuzzylib").info("Кластеризация точек (ν, b−a): %d из %d, кластеров %d",
                                      len(indices), len(selection.numbers), n_clusters)
    return result
