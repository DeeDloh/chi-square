"""Геометрия положительных α-срезов набора нечётких величин."""

from dataclasses import dataclass
import math
from typing import Iterable

from fuzzylib.core import ALPHAS, FuzzyNumber, validate_alpha


@dataclass(frozen=True)
class SectionFeatures:
    left: float
    right: float
    midpoint: float
    length: float
    normalized_length: float


def positive_alpha(alpha) -> float:
    alpha = validate_alpha(alpha)
    if alpha == 0:
        raise ValueError("Для конечного графика сечений выберите 0 < α ≤ 1: нулевой срез неограничен")
    return alpha


def alpha_cut_features(numbers: Iterable[FuzzyNumber], alpha: float) -> tuple[SectionFeatures, ...]:
    """m=(L+R)/2, ℓ=R−L, w=ℓ/max_A ℓ; при нулевом максимуме w=0.

    Максимум вычисляется по всему A, до любого отбора.
    """
    alpha = positive_alpha(alpha)
    bounds = [number.alpha_cut(alpha) for number in numbers]
    for left, right in bounds:
        if not math.isfinite(left) or not math.isfinite(right) or left > right:
            raise ValueError("Для графика нужны конечные упорядоченные границы α-среза")
    lengths = [right - left for left, right in bounds]
    if not all(math.isfinite(length) for length in lengths):
        raise ValueError("Длины α-срезов должны быть конечными")
    maximum = max(lengths, default=0.0)
    return tuple(SectionFeatures(left, right, left / 2 + right / 2, length,
                                 length / maximum if maximum else 0.0)
                 for (left, right), length in zip(bounds, lengths))


def curve_above_alpha(number: FuzzyNumber, alpha: float) -> tuple[list[float], list[float]]:
    """Полилиния μ(x) ≥ α с рассчитанными границами на введённом уровне."""
    alpha = positive_alpha(alpha)
    left, right = number.alpha_cut(alpha)
    levels = [i for i, value in enumerate(ALPHAS) if value > alpha]
    xs = ([left] + [number.lefts[i] for i in levels]
          + [number.rights[i] for i in reversed(levels)] + [right])
    ys = [alpha] + [ALPHAS[i] for i in levels] + [ALPHAS[i] for i in reversed(levels)] + [alpha]
    return xs, ys
