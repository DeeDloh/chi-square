"""Генерация наборов нечётких величин вида χ²."""

from __future__ import annotations

import logging
import math
import random
from typing import Literal

from fuzzylib.core import FuzzyNumber, chi2

SpreadMode = Literal["uniform", "narrow", "wide", "two_groups"]
SPREAD_MODES = ("uniform", "narrow", "wide", "two_groups")

log = logging.getLogger("fuzzylib")


def _sample_k(
    rng: random.Random,
    k_min: float,
    k_max: float,
    spread: SpreadMode,
) -> float:
    """Выбирает k в заданном диапазоне согласно выбранному режиму."""
    if k_min == k_max:
        return k_min

    width = k_max - k_min
    center = (k_min + k_max) / 2

    if spread == "uniform":
        value = rng.uniform(k_min, k_max)
    elif spread == "narrow":
        # Большинство значений концентрируется около середины диапазона.
        value = rng.gauss(center, width / 10)
    elif spread == "wide":
        # Более широкий нормальный разброс, чем в режиме narrow.
        value = rng.gauss(center, width / 3)
    elif spread == "two_groups":
        # Две группы около нижней и верхней четверти диапазона.
        group_center = k_min + width * 0.25 if rng.random() < 0.5 else k_min + width * 0.75
        value = rng.gauss(group_center, width / 18)
    else:
        raise ValueError(
            f"Неизвестный режим разброса {spread!r}. "
            f"Допустимые режимы: {', '.join(SPREAD_MODES)}"
        )

    return min(k_max, max(k_min, value))


def generate_chi2_numbers(
    count: int = 150,
    k_min: float = 2.0,
    k_max: float = 30.0,
    seed: int | None = None,
    spread: SpreadMode = "uniform",
) -> list[FuzzyNumber]:
    """Генерирует набор из 100–300 нечётких величин χ².

    Args:
        count: количество величин (от 100 до 300 включительно).
        k_min: минимальное допустимое число степеней свободы.
        k_max: максимальное допустимое число степеней свободы.
        seed: начальное состояние генератора для воспроизводимости.
        spread: режим распределения параметра k:
            * ``uniform`` — равномерно по всему диапазону;
            * ``narrow`` — узкая нормальная концентрация около середины;
            * ``wide`` — широкая нормальная концентрация около середины;
            * ``two_groups`` — две группы около четвертей диапазона.

    Returns:
        Список объектов ``FuzzyNumber``, созданных основной библиотекой.

    Note:
        Текущая реализация части A поддерживает χ²(k), но не хранит отдельные
        параметры сдвига и масштаба. Поэтому генератор B варьирует только k.
    """
    if isinstance(count, bool) or not isinstance(count, int) or not 100 <= count <= 300:
        raise ValueError("Количество величин должно быть целым числом от 100 до 300")
    if not math.isfinite(float(k_min)) or not math.isfinite(float(k_max)):
        raise ValueError("Границы k должны быть конечными числами")
    if k_min < 2:
        raise ValueError("k_min должно быть не меньше 2")
    if k_max < k_min:
        raise ValueError("k_max не должно быть меньше k_min")
    if spread not in SPREAD_MODES:
        raise ValueError(
            f"Неизвестный режим разброса {spread!r}. "
            f"Допустимые режимы: {', '.join(SPREAD_MODES)}"
        )

    rng = random.Random(seed)
    numbers: list[FuzzyNumber] = []

    for index in range(count):
        k = _sample_k(rng, float(k_min), float(k_max), spread)
        name = f"χ²_{index + 1:03d} (k={k:.2f})"
        numbers.append(chi2(k, name=name))

    log.info("Сгенерировано величин: %d, k от %g до %g, режим %s, seed %s",
             count, k_min, k_max, spread, seed)
    return numbers
