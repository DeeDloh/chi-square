"""Сравнение нечётких величин."""
import logging

from fuzzylib.core import ALPHAS, validate_alpha

log = logging.getLogger("fuzzylib")


def compare_alpha(a, b, alpha):
    """Строгий порядок по всем точкам срезов: 1 (A>B), -1 (A<B), иначе None.

    None означает пересечение или касание, включая одинаковые срезы;
    это не утверждение равенства самих нечётких величин.
    """
    alpha = validate_alpha(alpha)
    left_a, right_a = a.alpha_cut(alpha)
    left_b, right_b = b.alpha_cut(alpha)
    result = 1 if left_a > right_b else -1 if right_a < left_b else None
    log.info("Сравнение срезов: %s %s, α=%g, A=[%g; %g], B=[%g; %g], порядок=%s",
             a.name, b.name, alpha, left_a, right_a, left_b, right_b, result)
    return result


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
    log.info("Сравнение центров: %s=%g, %s=%g", a.name, da, b.name, db)
    if abs(da - db) < 1e-9:
        return 0
    if da < db:
        return -1
    return 1
