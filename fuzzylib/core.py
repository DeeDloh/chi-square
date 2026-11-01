"""Нечёткие величины вида χ², заданные α-срезами."""
import logging
import math

log = logging.getLogger("fuzzylib")

# Уровни α. Носитель χ² бесконечен, поэтому нижний уровень 0.01, а не 0.
ALPHAS = [0.01] + [i / 20 for i in range(1, 21)]


class FuzzyNumber:
    """Нечёткая величина: на уровне ALPHAS[i] её срез равен [lefts[i], rights[i]]."""

    def __init__(self, lefts, rights, name="", k=None):
        self.lefts = lefts
        self.rights = rights
        self.name = name
        self.k = k

    def defuzzify(self):
        """Чёткое значение: середины срезов, усреднённые с весами α."""
        total = 0
        for i in range(len(ALPHAS)):
            total += ALPHAS[i] * (self.lefts[i] + self.rights[i]) / 2
        return total / sum(ALPHAS)

    def points(self):
        """Точки (xs, ys) графика функции принадлежности."""
        xs = self.lefts + self.rights[::-1]
        ys = ALPHAS + ALPHAS[::-1]
        return xs, ys

    def __str__(self):
        return "%s: носитель [%.2f; %.2f], ядро [%.2f; %.2f], центр %.2f" % (
            self.name, self.lefts[0], self.rights[0],
            self.lefts[-1], self.rights[-1], self.defuzzify())

    def calculate(self, other, sign):
        """Операция над величинами (sign: + - * / min max) по α-срезам."""
        if not isinstance(other, FuzzyNumber):
            other = crisp(other)
        lefts = []
        rights = []
        for i in range(len(ALPHAS)):
            a1, a2 = self.lefts[i], self.rights[i]
            b1, b2 = other.lefts[i], other.rights[i]
            if sign == "+":
                left, right = a1 + b1, a2 + b2
            elif sign == "-":
                left, right = a1 - b2, a2 - b1
            elif sign == "*":
                products = [a1 * b1, a1 * b2, a2 * b1, a2 * b2]
                left, right = min(products), max(products)
            elif sign == "/":
                if b1 <= 0 <= b2:
                    raise ZeroDivisionError("Делитель %s содержит 0" % other.name)
                quotients = [a1 / b1, a1 / b2, a2 / b1, a2 / b2]
                left, right = min(quotients), max(quotients)
            elif sign == "min":
                left, right = min(a1, b1), min(a2, b2)
            elif sign == "max":
                left, right = max(a1, b1), max(a2, b2)
            else:
                raise ValueError("Неизвестная операция: " + sign)
            lefts.append(left)
            rights.append(right)
        result = FuzzyNumber(lefts, rights, "(%s %s %s)" % (self.name, sign, other.name))
        log.info("Операция %s", result)
        return result

    def __add__(self, other):
        return self.calculate(other, "+")

    def __sub__(self, other):
        return self.calculate(other, "-")

    def __mul__(self, other):
        return self.calculate(other, "*")

    def __truediv__(self, other):
        return self.calculate(other, "/")


def membership(k, x):
    """μ(x) = f_k(x) / f_k(m) = (x/m)^(k/2-1) * e^(-(x-m)/2), где m = k - 2 — мода."""
    m = k - 2
    if m == 0:
        return math.exp(-x / 2)
    if x <= 0:
        return 0.0
    return (x / m) ** (k / 2 - 1) * math.exp(-(x - m) / 2)


def chi2(k, name=""):
    """Нечёткая величина вида χ² с k степенями свободы (k >= 2)."""
    if k < 2:
        raise ValueError("k должно быть не меньше 2")
    m = k - 2
    lefts = []
    rights = []
    for alpha in ALPHAS:
        # Левая граница: на [0, m] μ возрастает, ищем μ(x) = α делением пополам
        lo, hi = 0, m
        for _ in range(50):
            mid = (lo + hi) / 2
            if membership(k, mid) < alpha:
                lo = mid
            else:
                hi = mid
        lefts.append(hi)

        # Правая граница: справа от m μ убывает
        lo, hi = m, m + 1
        while membership(k, hi) >= alpha:
            hi = hi * 2
        for _ in range(50):
            mid = (lo + hi) / 2
            if membership(k, mid) >= alpha:
                lo = mid
            else:
                hi = mid
        rights.append(lo)

    number = FuzzyNumber(lefts, rights, name or "χ²(%g)" % k, k)
    log.info("Создана %s", number)
    return number


def crisp(value):
    """Обычное число как нечёткая величина: все срезы равны [value, value]."""
    return FuzzyNumber([value] * len(ALPHAS), [value] * len(ALPHAS), "%g" % value)
