"""Нечёткие величины вида χ², заданные α-срезами."""
import logging
import math
from bisect import bisect_left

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
        self._tail_cut = None
        self._constant_cut = None

    def alpha_cut(self, alpha):
        """Слабый α-срез {x: μ(x) >= α}; при α=0 это вся ось.

        Для χ² границы рассчитываются непосредственно. Для результатов операций
        между сохранёнными уровнями используется линейная интерполяция.
        Ниже 0.01 сетка дополняется положительными уровнями по операндам.
        """
        alpha = validate_alpha(alpha)
        if alpha == 0:
            return -math.inf, math.inf
        if self.k is not None:
            return _chi2_alpha_cut(self.k, alpha)
        if self._constant_cut is not None:
            return self._constant_cut
        index = bisect_left(ALPHAS, alpha)
        if index < len(ALPHAS) and ALPHAS[index] == alpha:
            return self.lefts[index], self.rights[index]
        if index == 0:
            if self._tail_cut is None:
                raise ValueError("Для α ниже 0,01 нужны исходные величины: "
                                 "по одной таблице срезов хвосты восстановить нельзя")
            # Не экстраполируем конечный срез к бесконечному носителю.
            # Добавляем конечные опорные срезы, уменьшая α вдвое.
            upper = ALPHAS[0]
            while upper / 2 > alpha:
                upper /= 2
            lower = upper / 2
            if alpha == upper:
                return self._tail_cut(upper)
            if lower == 0:
                return self._tail_cut(alpha)
            try:
                low_cut = self._tail_cut(lower)
                high_cut = self._tail_cut(upper)
            except ZeroDivisionError:
                # Нельзя интерполировать через уровень, на котором деление
                # не определено. Добавляем сам запрошенный конечный срез;
                # если ноль входит и в его делитель, ошибка сохраняется.
                return self._tail_cut(alpha)
        else:
            lower, upper = ALPHAS[index - 1], ALPHAS[index]
            low_cut = self.lefts[index - 1], self.rights[index - 1]
            high_cut = self.lefts[index], self.rights[index]
        weight = (alpha - lower) / (upper - lower)
        return tuple(a + weight * (b - a) for a, b in zip(low_cut, high_cut))

    def alpha_cut_is_approximate(self, alpha):
        """Нужна ли пометка о приближении при интерполяции среза."""
        alpha = validate_alpha(alpha)
        return (alpha > 0 and self.k is None and self._constant_cut is None
                and alpha not in ALPHAS)

    def contains(self, x, alpha):
        """Проверка μ(x) >= α; для табличной величины — по её срезу."""
        alpha = validate_alpha(alpha)
        x = float(x)
        if not math.isfinite(x):
            raise ValueError("x должно быть конечным числом")
        if alpha == 0:
            result = True
        elif self.k is not None:
            # Сравнение логарифмов не теряет очень малые положительные μ.
            result = (x == self.k - 2 if alpha == 1
                      else _log_membership(self.k, x) >= math.log(alpha))
        else:
            left, right = self.alpha_cut(alpha)
            result = left <= x <= right
        log.info("Принадлежность: %s, x=%g, α=%g, μ(x) >= α: %s",
                 self.name, x, alpha, result)
        return result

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
        return "%s: Приближённый носитель при α = 0,01 [%.2f; %.2f], ядро [%.2f; %.2f], центр %.2f" % (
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
        result._tail_cut = lambda alpha: _interval_operation(
            self.alpha_cut(alpha), other.alpha_cut(alpha), sign)
        log.info("Операция %s", result)
        return result


def membership(k, x):
    """μ(x) = f_k(x) / f_k(m) = (x/m)^(k/2-1) * e^(-(x-m)/2), где m = k - 2 — мода."""
    return math.exp(_log_membership(k, x))


def _log_membership(k, x):
    if not math.isfinite(k) or k < 2:
        raise ValueError("k должно быть конечным числом не меньше 2")
    if math.isnan(x):
        raise ValueError("x не должно быть NaN")
    m = k - 2
    if x < 0 or math.isinf(x):
        return -math.inf
    if m == 0:
        return -x / 2
    if x <= 0:
        return -math.inf
    # Логарифмическая форма не переполняется при больших k.
    offset = (x - m) / m
    log_ratio = math.log1p(offset) if offset > -1 else math.log(x) - math.log(m)
    exponent = (k / 2 - 1) * log_ratio - (x - m) / 2
    return min(0.0, exponent)


def validate_alpha(alpha):
    """Проверяет произвольный конечный уровень α от 0 до 1."""
    try:
        alpha = float(alpha)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("α должно быть числом от 0 до 1") from None
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("α должно быть конечным числом от 0 до 1")
    return alpha


def _chi2_alpha_cut(k, alpha):
    """Границы положительного среза χ² без привязки к ALPHAS."""
    m = k - 2
    if alpha == 1:
        return m, m
    log_alpha = math.log(alpha)
    if m == 0:
        return 0.0, -2 * log_alpha

    # Слева ищем в log(x/m), чтобы разрешать очень малые положительные границы.
    lo, hi = -1.0, 0.0
    while (m / 2) * (lo - math.expm1(lo)) > log_alpha:
        lo *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if (m / 2) * (mid - math.expm1(mid)) < log_alpha:
            lo = mid
        else:
            hi = mid
    left = math.exp(math.log(m) + hi)
    # После exp граница может округлиться наружу или к нулю. Берём ближайшую
    # представимую точку внутри среза, чтобы его границы проходили contains().
    while left < m and _log_membership(k, left) < log_alpha:
        left = math.nextafter(left, m)

    lo, hi = m, m + max(1.0, math.sqrt(m))
    while _log_membership(k, hi) >= log_alpha:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if _log_membership(k, mid) >= log_alpha:
            lo = mid
        else:
            hi = mid
    return left, lo


def _interval_operation(a, b, sign):
    """Те же интервальные формулы для дополнительных положительных уровней."""
    a1, a2 = a
    b1, b2 = b
    if sign == "+":
        return a1 + b1, a2 + b2
    if sign == "-":
        return a1 - b2, a2 - b1
    if sign == "min":
        return min(a1, b1), min(a2, b2)
    if sign == "max":
        return max(a1, b1), max(a2, b2)
    if sign == "*":
        values = [a1 * b1, a1 * b2, a2 * b1, a2 * b2]
    elif sign == "/":
        if b1 <= 0 <= b2:
            raise ZeroDivisionError("Срез делителя содержит 0 на заданном α-уровне")
        values = [a1 / b1, a1 / b2, a2 / b1, a2 / b2]
    else:
        raise ValueError("Неизвестная операция")
    return min(values), max(values)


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
    result = FuzzyNumber([value] * len(ALPHAS), [value] * len(ALPHAS), "%g" % value)
    result._constant_cut = (value, value)
    return result


def to_fuzzy(value):
    """Возвращает value как FuzzyNumber (обычное число превращается через crisp)."""
    if isinstance(value, FuzzyNumber):
        return value
    return crisp(value)
