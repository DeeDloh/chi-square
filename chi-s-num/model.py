import math



class ChiSquareFuzzy:
    def __init__(self, k):
        if k <= 0:
            raise ValueError("k должно быть положительным")
        self.k = k

    def __sub__(self, other):
        # Вычитание
        pass

    def __mul__(self, other):
        # Умножение
        pass
    def __truediv__(self, other):
        # Деление
        pass

    def test(self, x):
        if x <= 0:
            return 0.0

        return (
                x ** (self.k / 2 - 1)
                * math.exp(-x / 2)
                / (2 ** (self.k / 2) * math.gamma(self.k / 2))
        )

    def membership(self, x):
        # Функция принадлежности
        if x <= 0:
            return 0.0

        maximum = chi_square_density(k - 2, k)
        return chi_square_density(x, k) / maximum