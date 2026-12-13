"""Нечёткое подмножество набора нечётких величин: ν: A → [0, 1]."""

from __future__ import annotations

import ast
import json
import logging
import math
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

from fuzzylib.core import ALPHAS, FuzzyNumber
from fuzzylib.sections import SectionFeatures, alpha_cut_features

log = logging.getLogger("fuzzylib")
_COMPARISONS = {">": operator.gt, ">=": operator.ge, "<=": operator.le, "<": operator.lt}


@dataclass(frozen=True)
class FuzzySubset:
    """Значения ν на A и пороговое подмножество с выбранным сравнением."""

    source: tuple[FuzzyNumber, ...]
    degrees: tuple[float, ...]
    threshold: float
    indices: tuple[int, ...]
    comparison: str = ">"

    @property
    def comparison_symbol(self) -> str:
        return {">=": "≥", "<=": "≤"}.get(self.comparison, self.comparison)

    @property
    def members(self) -> tuple[FuzzyNumber, ...]:
        return tuple(self.source[i] for i in self.indices)


def select_fuzzy_subset(
    numbers: Iterable[FuzzyNumber],
    nu: Callable[[FuzzyNumber], float],
    threshold: float,
    comparison: str = ">",
) -> FuzzySubset:
    """Вычисляет заданную пользователем ν для каждого объекта A ровно один раз.

    ν относится ко всей нечёткой величине xᵢ, а не к числовой точке её
    внутренней функции μ. Значения за пределами [0, 1] не нормируются скрыто.
    """
    if not isinstance(comparison, str) or comparison not in _COMPARISONS:
        raise ValueError("Условие отбора должно быть >, >=, <= или <")
    try:
        threshold = float(threshold)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Порог P должен быть числом от 0 до 1") from None
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Порог P должен быть конечным числом от 0 до 1")
    if not callable(nu):
        raise TypeError("ν должна быть функцией нечёткой величины")
    source = tuple(numbers)
    degrees = []
    for i, number in enumerate(source):
        if not isinstance(number, FuzzyNumber):
            raise TypeError(f"Элемент A № {i + 1} должен быть нечёткой величиной")
        try:
            value = float(nu(number))
        except (ValueError, TypeError, ArithmeticError) as error:
            raise ValueError(f"Не удалось вычислить ν(x_{i + 1}): {error}") from None
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"ν(x_{i + 1}) = {value:g}; требуется значение от 0 до 1")
        degrees.append(value)
    compare = _COMPARISONS[comparison]
    indices = tuple(i for i, value in enumerate(degrees) if compare(value, threshold))
    result = FuzzySubset(source, tuple(degrees), threshold, indices, comparison)
    log.info("Отбор Ā: |A|=%d, P=%g, условие ν(xᵢ)%sP, |Ā|=%d",
             len(source), threshold, comparison, len(indices))
    return result


_FUNCTIONS = {"abs": abs, "min": min, "max": max,
              "exp": math.exp, "sqrt": math.sqrt, "log": math.log}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def compile_membership_expression(
    expression: str, *, sections: Mapping[FuzzyNumber, SectionFeatures] | None = None,
) -> Callable[[FuzzyNumber], float]:
    """Разбирает арифметическую формулу ν(c, k) без eval и исполнения Python.

    c = defuzzify(xᵢ), k = параметр исходной χ²-величины;
    m, l, w — середина, длина и нормированная длина переданного среза. Поддерживаются
    +, -, *, /, ** и abs, min, max, exp, sqrt, log. Формула ограничена по
    длине и числу узлов; операции выполняются над float.
    """
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 512:
        raise ValueError("Введите формулу ν длиной от 1 до 512 символов")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        raise ValueError("Ошибка формулы ν: используйте числа, c, k, m, l, w и арифметические операции") from None
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("Формула ν слишком сложная")

    def validate(node, depth=0):
        if depth > 32:
            raise ValueError("Формула ν слишком сложная")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(float(node.value)):
                raise ValueError("Числа в формуле ν должны быть конечными")
        elif isinstance(node, ast.Name) and node.id in ("c", "k", "m", "l", "w", "lmax"):
            pass
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            validate(node.left, depth + 1)
            validate(node.right, depth + 1)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            validate(node.operand, depth + 1)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in _FUNCTIONS and not node.keywords):
            if not node.args or (node.func.id in ("abs", "exp", "sqrt", "log") and len(node.args) != 1):
                raise ValueError(f"Проверьте число аргументов {node.func.id} в формуле ν")
            if node.func.id in ("min", "max") and len(node.args) < 2:
                raise ValueError("min и max в формуле ν требуют хотя бы два числа")
            for arg in node.args:
                validate(arg, depth + 1)
        else:
            raise ValueError("В формуле ν разрешены c, k, m, l, w, lmax, числа и abs/min/max/exp/sqrt/log")

    try:
        validate(tree.body)
    except OverflowError:
        raise ValueError("Слишком большое число в формуле ν") from None

    maximum_length = max((s.length for s in sections.values()), default=0.0) if sections is not None else None

    def evaluate(node, number):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "c":
                return number.defuzzify()
            if node.id in ("m", "l", "w", "lmax"):
                if sections is None or number not in sections:
                    raise ValueError("Для m, l и w нужны α-срезы всего набора A")
                if node.id == "lmax":
                    return maximum_length
                feature = sections[number]
                return {"m": feature.midpoint, "l": feature.length, "w": feature.normalized_length}[node.id]
            if number.k is None:
                raise ValueError("У этой величины нет параметра k; используйте центр c")
            return float(number.k)
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](evaluate(node.operand, number))
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](evaluate(node.left, number), evaluate(node.right, number))
        return _FUNCTIONS[node.func.id](*(evaluate(arg, number) for arg in node.args))

    return lambda number: evaluate(tree.body, number)


def export_fuzzy_subset_json(subset: FuzzySubset, path: str | Path, definition: str = "", *,
                             alpha: float | None = None) -> None:
    """Сохраняет найденное Ā с ν, P и номерами элементов в исходном A."""
    payload = {
        "definition": definition, "comparison": subset.comparison, "P": subset.threshold,
        "source_count": len(subset.source), "selected_count": len(subset.indices),
        "alphas": list(ALPHAS),
        "members": [{"index": i + 1, "name": subset.source[i].name,
                     "k": subset.source[i].k, "center": subset.source[i].defuzzify(),
                     "nu": subset.degrees[i], "lefts": list(subset.source[i].lefts),
                     "rights": list(subset.source[i].rights)} for i in subset.indices],
    }
    if alpha is not None:
        sections = alpha_cut_features(subset.source, alpha)
        payload["alpha"] = float(alpha)
        payload["max_section_length"] = max((s.length for s in sections), default=0.0)
        for member, i in zip(payload["members"], subset.indices):
            section = sections[i]
            member["section"] = {"left": section.left, "right": section.right,
                                 "m": section.midpoint, "l": section.length,
                                 "w": section.normalized_length}
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
    log.info("Экспорт Ā: %d элементов, P=%g, файл %s", len(subset.indices), subset.threshold, path)
