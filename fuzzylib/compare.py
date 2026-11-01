"""Сравнение нечётких величин."""
from fuzzylib.core import ALPHAS


def possibility(a, b):
    """Возможность A >= B: наибольшее α, при котором правый край A >= левого края B."""
    result = 0.0
    for i in range(len(ALPHAS)):
        if a.rights[i] >= b.lefts[i]:
            result = ALPHAS[i]
    return result


def necessity(a, b):
    """Необходимость A > B = 1 - возможность A <= B."""
    result = 0.0
    for i in range(len(ALPHAS)):
        if a.lefts[i] <= b.rights[i]:
            result = ALPHAS[i]
    return 1 - result


def compare_numbers(a, b):
    """По чётким значениям: -1 если A < B, 0 если равны, 1 если A > B."""
    da = a.defuzzify()
    db = b.defuzzify()
    if abs(da - db) < 1e-9:
        return 0
    if da < db:
        return -1
    return 1
