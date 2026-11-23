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

    # Операции (a + b, a - b, a * b, a / b, min, max).
    # Каждая выполняется над α-срезами одного уровня:
    # срез A = [a1, a2], срез B = [b1, b2].

    def __add__(self, other):
        """A + B: срез [a1 + b1, a2 + b2]."""
        other = to_fuzzy(other)
        lefts = []
        rights = []
        for i in range(len(ALPHAS)):
            lefts.append(self.lefts[i] + other.lefts[i])
            rights.append(self.rights[i] + other.rights[i])
        return self.make_result(other, "+", lefts, rights)

    def __sub__(self, other):
        """A - B: срез [a1 - b2, a2 - b1]."""
        other = to_fuzzy(other)
        lefts = []
        rights = []
        for i in range(len(ALPHAS)):
            lefts.append(self.lefts[i] - other.rights[i])
            rights.append(self.rights[i] - other.lefts[i])
        return self.make_result(other, "-", lefts, rights)

    def __mul__(self, other):
        """A * B: срез [min, max] из произведений a1*b1, a1*b2, a2*b1, a2*b2."""
        other = to_fuzzy(other)
        lefts = []
        rights = []
        for i in range(len(ALPHAS)):
            a1, a2 = self.lefts[i], self.rights[i]
            b1, b2 = other.lefts[i], other.rights[i]
            products = [a1 * b1, a1 * b2, a2 * b1, a2 * b2]
            lefts.append(min(products))
            rights.append(max(products))
        return self.make_result(other, "*", lefts, rights)

    def __truediv__(self, other):
        """A / B: срез [min, max] из частных a1/b1, a1/b2, a2/b1, a2/b2; 0 не должен входить в [b1, b2]."""
        other = to_fuzzy(other)
        lefts = []
        rights = []
        for i in range(len(ALPHAS)):
            a1, a2 = self.lefts[i], self.rights[i]
            b1, b2 = other.lefts[i], other.rights[i]
            if b1 <= 0 <= b2:
                raise ZeroDivisionError("Делитель %s содержит 0" % other.name)
            quotients = [a1 / b1, a1 / b2, a2 / b1, a2 / b2]
            lefts.append(min(quotients))
            rights.append(max(quotients))
        return self.make_result(other, "/", lefts, rights)

    def minimum(self, other):
        """min(A, B): срез [min(a1, b1), min(a2, b2)]."""
        other = to_fuzzy(other)
        lefts = []
        rights = []
        for i in range(len(ALPHAS)):
            lefts.append(min(self.lefts[i], other.lefts[i]))
            rights.append(min(self.rights[i], other.rights[i]))
        return self.make_result(other, "min", lefts, rights)

    def maximum(self, other):
        """max(A, B): срез [max(a1, b1), max(a2, b2)]."""
        other = to_fuzzy(other)
        lefts = []
        rights = []
        for i in range(len(ALPHAS)):
            lefts.append(max(self.lefts[i], other.lefts[i]))
            rights.append(max(self.rights[i], other.rights[i]))
        return self.make_result(other, "max", lefts, rights)

    def make_result(self, other, sign, lefts, rights):
        """Создаёт величину-результат операции и записывает её в журнал."""
        result = FuzzyNumber(lefts, rights, "(%s %s %s)" % (self.name, sign, other.name))
        log.info("Операция %s", result)
        return result


def membership(k, x):
    """μ(x) = f_k(x) / f_k(m) = (x/m)^(k/2-1) * e^(-(x-m)/2), где m = k - 2 — мода."""
    if not math.isfinite(k) or k < 2:
        raise ValueError("k должно быть конечным числом не меньше 2")
    if math.isnan(x):
        raise ValueError("x не должно быть NaN")
    m = k - 2
    if x < 0 or math.isinf(x):
        return 0.0
    if m == 0:
        return math.exp(-x / 2)
    if x <= 0:
        return 0.0
    # Логарифмическая форма не переполняется при больших k.
    offset = (x - m) / m
    log_ratio = math.log1p(offset) if offset > -1 else math.log(x) - math.log(m)
    exponent = (k / 2 - 1) * log_ratio - (x - m) / 2
    return math.exp(min(0.0, exponent))


def chi2(k, name=""):
    """Нечёткая величина вида χ² с k степенями свободы (k >= 2)."""
    if not math.isfinite(k) or k < 2:
        raise ValueError("k должно быть конечным числом не меньше 2")
    m = k - 2
    lefts = []
    rights = []
    for alpha in ALPHAS:
        if alpha == 1:
            lefts.append(m)
            rights.append(m)
            continue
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


def to_fuzzy(value):
    """Возвращает value как FuzzyNumber (обычное число превращается через crisp)."""
    if isinstance(value, FuzzyNumber):
        return value
    return crisp(value)
