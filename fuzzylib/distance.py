"""Метрики расстояния между нечёткими величинами.

Модуль работает с существующим представлением части A: у FuzzyNumber имеются
массивы lefts/rights, задающие границы α-срезов. Для L1, L2 и Хэмминга
восстанавливается приближённый профиль μ(x) линейной интерполяцией границ.
"""

from __future__ import annotations

from typing import Iterable, Literal

import numpy as np

from fuzzylib.core import ALPHAS, FuzzyNumber

DistanceMetric = Literal["l1", "l2", "alpha", "alpha_l1", "alpha_l2", "hamming"]
PROFILE_METRICS = {"l1", "l2", "hamming"}
ALPHA_METRICS = {"alpha", "alpha_l1", "alpha_l2"}
ALL_METRICS = ("l1", "l2", "alpha_l1", "alpha_l2", "hamming")


def _validate_number(number: FuzzyNumber) -> None:
    """Проверяет, что объект совместим с ядром из части A."""
    if not hasattr(number, "lefts") or not hasattr(number, "rights"):
        raise TypeError("Ожидался FuzzyNumber с массивами lefts и rights")
    if len(number.lefts) != len(ALPHAS) or len(number.rights) != len(ALPHAS):
        raise ValueError("Число границ α-срезов не совпадает с ALPHAS из core.py")
    if any(left > right for left, right in zip(number.lefts, number.rights)):
        raise ValueError("Некорректный α-срез: левая граница больше правой")


def _alpha_arrays(number: FuzzyNumber) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _validate_number(number)
    lefts = np.asarray(number.lefts, dtype=float)
    rights = np.asarray(number.rights, dtype=float)
    alphas = np.asarray(ALPHAS, dtype=float)
    if not np.all(np.isfinite(lefts)) or not np.all(np.isfinite(rights)):
        raise ValueError("Границы α-срезов должны быть конечными числами")
    if np.any(np.diff(lefts) < -1e-9):
        raise ValueError("Левые границы α-срезов должны быть неубывающими")
    if np.any(np.diff(rights) > 1e-9):
        raise ValueError("Правые границы α-срезов должны быть невозрастающими")
    return lefts, rights, alphas


def _compress_knots(x_values: np.ndarray, y_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Сортирует узлы и объединяет одинаковые x, оставляя максимальный y."""
    order = np.argsort(x_values, kind="stable")
    x_sorted = x_values[order]
    y_sorted = y_values[order]
    unique_x, inverse = np.unique(x_sorted, return_inverse=True)
    unique_y = np.zeros(len(unique_x), dtype=float)
    np.maximum.at(unique_y, inverse, y_sorted)
    return unique_x, unique_y


def _membership_profile(number: FuzzyNumber, x_grid: np.ndarray) -> np.ndarray:
    """Восстанавливает μ(x) как минимум левой и правой ветвей.

    Восстановление линейное между имеющимися уровнями ALPHAS. Это позволяет
    сравнивать нечёткие величины, не требуя изменения core.py.
    """
    lefts, rights, alphas = _alpha_arrays(number)

    left_x, left_y = _compress_knots(lefts, alphas)
    right_x, right_y = _compress_knots(rights[::-1], alphas[::-1])

    left_profile = np.interp(x_grid, left_x, left_y, left=0.0, right=1.0)
    right_profile = np.interp(x_grid, right_x, right_y, left=1.0, right=0.0)
    return np.clip(np.minimum(left_profile, right_profile), 0.0, 1.0)


def _common_grid(
    numbers: Iterable[FuzzyNumber],
    grid_size: int = 512,
) -> np.ndarray:
    numbers = list(numbers)
    if not numbers:
        raise ValueError("Нельзя построить сетку для пустого набора")
    if grid_size < 16:
        raise ValueError("grid_size должно быть не меньше 16")

    all_lefts: list[float] = []
    all_rights: list[float] = []
    for number in numbers:
        lefts, rights, _ = _alpha_arrays(number)
        all_lefts.extend(lefts.tolist())
        all_rights.extend(rights.tolist())

    lower = min(all_lefts)
    upper = max(all_rights)
    if upper < lower:
        raise ValueError("Некорректный общий диапазон нечётких величин")
    if np.isclose(lower, upper):
        return np.asarray([lower], dtype=float)

    regular_grid = np.linspace(lower, upper, grid_size)
    # Добавление границ α-срезов делает сетку точнее, особенно при узких числах.
    return np.unique(np.concatenate((regular_grid, all_lefts, all_rights)))


def alpha_cut_distance(
    a: FuzzyNumber,
    b: FuzzyNumber,
    norm: Literal["l1", "l2"] = "l2",
) -> float:
    """Расстояние между наборами α-срезов.

    L1: среднее абсолютное отклонение обеих границ.
    L2: корень из среднего квадрата отклонений обеих границ.
    """
    left_a, right_a, _ = _alpha_arrays(a)
    left_b, right_b, _ = _alpha_arrays(b)
    delta = np.concatenate((left_a - left_b, right_a - right_b))

    if norm == "l1":
        return float(np.mean(np.abs(delta)))
    if norm == "l2":
        return float(np.sqrt(np.mean(np.square(delta))))
    raise ValueError("norm должен быть 'l1' или 'l2'")


def _profile_distance(
    profile_a: np.ndarray,
    profile_b: np.ndarray,
    x_grid: np.ndarray,
    metric: str,
    tolerance: float,
) -> float:
    difference = profile_a - profile_b
    if metric == "hamming":
        # Относительное расстояние Хэмминга: среднее |μA - μB| по сетке.
        # Отличия не больше tolerance считаются шумом дискретизации.
        absolute = np.abs(difference)
        absolute[absolute <= tolerance] = 0.0
        return float(np.mean(absolute))
    if len(x_grid) == 1:
        return 0.0

    widths = np.diff(x_grid)
    if metric == "l1":
        area = np.sum((np.abs(difference[:-1]) + np.abs(difference[1:])) * 0.5 * widths)
        return float(area)
    if metric == "l2":
        area = np.sum((difference[:-1] ** 2 + difference[1:] ** 2) * 0.5 * widths)
        return float(np.sqrt(max(0.0, area)))
    raise ValueError(f"Неизвестная метрика профиля: {metric}")


def fuzzy_distance(
    a: FuzzyNumber,
    b: FuzzyNumber,
    metric: DistanceMetric = "l2",
    grid_size: int = 512,
    tolerance: float = 1e-6,
) -> float:
    """Вычисляет расстояние между двумя нечёткими величинами.

    Поддерживаемые метрики:
        ``l1`` — интеграл |μA(x) - μB(x)|;
        ``l2`` — корень из интеграла (μA(x) - μB(x))²;
        ``alpha_l1`` — L1 по границам α-срезов;
        ``alpha_l2`` / ``alpha`` — L2 по границам α-срезов;
        ``hamming`` — среднее |μA(x) - μB(x)| по точкам общей сетки.
    """
    if metric in ALPHA_METRICS:
        norm = "l1" if metric == "alpha_l1" else "l2"
        return alpha_cut_distance(a, b, norm=norm)
    if metric not in PROFILE_METRICS:
        raise ValueError(f"Неизвестная метрика {metric!r}. Допустимые: {', '.join(ALL_METRICS)}")
    if tolerance < 0:
        raise ValueError("tolerance не может быть отрицательным")

    grid = _common_grid((a, b), grid_size=grid_size)
    profile_a = _membership_profile(a, grid)
    profile_b = _membership_profile(b, grid)
    return _profile_distance(profile_a, profile_b, grid, metric, tolerance)


def pairwise_distance_matrix(
    numbers: Iterable[FuzzyNumber],
    metric: DistanceMetric = "l2",
    grid_size: int = 512,
    tolerance: float = 1e-6,
) -> np.ndarray:
    """Строит симметричную матрицу попарных расстояний размера N × N."""
    items = list(numbers)
    if not items:
        raise ValueError("Набор нечётких величин не должен быть пустым")
    if tolerance < 0:
        raise ValueError("tolerance не может быть отрицательным")

    matrix = np.zeros((len(items), len(items)), dtype=float)

    if metric in ALPHA_METRICS:
        norm = "l1" if metric == "alpha_l1" else "l2"
        bounds = [_alpha_arrays(number)[:2] for number in items]
        for i in range(len(items)):
            left_i, right_i = bounds[i]
            for j in range(i + 1, len(items)):
                left_j, right_j = bounds[j]
                delta = np.concatenate((left_i - left_j, right_i - right_j))
                if norm == "l1":
                    value = float(np.mean(np.abs(delta)))
                else:
                    value = float(np.sqrt(np.mean(np.square(delta))))
                matrix[i, j] = matrix[j, i] = value
        return matrix

    if metric not in PROFILE_METRICS:
        raise ValueError(f"Неизвестная метрика {metric!r}. Допустимые: {', '.join(ALL_METRICS)}")

    grid = _common_grid(items, grid_size=grid_size)
    profiles = [_membership_profile(number, grid) for number in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            value = _profile_distance(profiles[i], profiles[j], grid, metric, tolerance)
            matrix[i, j] = matrix[j, i] = value
    return matrix


# Удобное короткое имя для внешнего кода.
distance_matrix = pairwise_distance_matrix
