"""Компактная вкладка операций, α-срезов и сравнения."""

import logging
import math
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app_gui.controls import NamedChoice
from app_gui.theme import configure_theme, resize_plot_fonts
from fuzzylib import (FuzzyNumber, chi2, compare_alpha, compare_numbers,
                      necessity, possibility)
from fuzzylib.core import validate_alpha

log = logging.getLogger("fuzzylib")
OPERATIONS = {
    "+": FuzzyNumber.__add__, "-": FuzzyNumber.__sub__,
    "*": FuzzyNumber.__mul__, "/": FuzzyNumber.__truediv__,
    "min": FuzzyNumber.minimum, "max": FuzzyNumber.maximum,
}
OPERATION_LABELS = {"+": "A + B", "-": "A − B", "*": "A × B", "/": "A / B",
                    "min": "min(A, B)", "max": "max(A, B)"}


def format_interval(bounds):
    def endpoint(value):
        if math.isinf(value):
            return "−∞" if value < 0 else "+∞"
        return f"{value:.6g}"
    left, right = bounds
    return f"{'(' if math.isinf(left) else '['}{endpoint(left)}; {endpoint(right)}{')' if math.isinf(right) else ']'}"


class OperationsTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=8)
        configure_theme(self)
        self.k_a = tk.StringVar(value="4")
        self.k_b = tk.StringVar(value="8")
        self.sign = tk.StringVar(value="+")
        self.alpha_var = tk.StringVar(value="0.5")
        self.x_var = tk.StringVar(value="5")
        self.result = None
        self._result_key = None

        controls = ttk.LabelFrame(self, text="1. Задать величины и операцию", padding=10)
        controls.grid(row=0, column=0, sticky="ew")
        inputs = ttk.Frame(controls)
        inputs.pack(anchor="w")
        for label, variable in (("Параметр k величины A", self.k_a), ("k величины B", self.k_b),
                                ("Уровень α (0–1)", self.alpha_var)):
            ttk.Label(inputs, text=label).pack(side=tk.LEFT)
            ttk.Entry(inputs, textvariable=variable, width=7).pack(side=tk.LEFT, padx=(4, 12))
        NamedChoice(inputs, self.sign, OPERATION_LABELS, width=10).pack(side=tk.LEFT)
        actions = ttk.Frame(controls)
        actions.pack(anchor="w", pady=(8, 0))
        ttk.Label(actions, text="x").pack(side=tk.LEFT)
        ttk.Entry(actions, textvariable=self.x_var, width=7).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Button(actions, text="Проверить принадлежность", command=self.check_membership).pack(side=tk.LEFT)
        ttk.Button(actions, text="Вычислить операцию", style="Accent.TButton", command=self.calculate).pack(side=tk.LEFT, padx=8)
        ttk.Button(actions, text="Сравнить", command=self.compare).pack(side=tk.LEFT)
        ttk.Label(self, text="k ≥ 2 задаёт форму χ². Линии A и B — исходные величины; третья линия — результат операции.",
                  style="Muted.TLabel").grid(
            row=1, column=0, sticky="w", pady=6)

        self.figure = Figure(figsize=(8, 3.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew")
        output_frame = ttk.LabelFrame(self, text="2. Результат и пояснения", padding=8)
        output_frame.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        self.output = tk.Text(output_frame, height=5, wrap=tk.WORD, state=tk.DISABLED,
                              background="white", relief=tk.FLAT)
        self.output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(output_frame, command=self.output.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.output.configure(yscrollcommand=scrollbar.set)
        self.rowconfigure(2, weight=1)
        self.columnconfigure(0, weight=1)
        self.calculate()

    def _read_input(self):
        a, b = chi2(float(self.k_a.get()), "A"), chi2(float(self.k_b.get()), "B")
        alpha = validate_alpha(self.alpha_var.get())
        key = (a.k, b.k, self.sign.get())
        if key != self._result_key:
            self.result = None
        return a, b, alpha

    def _write_output(self, text):
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)
        self.output.configure(state=tk.DISABLED)

    def _error(self, error):
        text = str(error)
        if isinstance(error, ValueError) and "could not convert" in text:
            text = "Введите числа в поля k, α и x; десятичный разделитель — точка."
        self._write_output(f"Ошибка: {text}")
        log.info("Ошибка ввода/вычисления: %s", error)

    def _cut_text(self, number, alpha, label=None):
        approximate = " ≈ (интерполяция)" if number.alpha_cut_is_approximate(alpha) else ""
        return f"{label or number.name}: {format_interval(number.alpha_cut(alpha))}{approximate}"

    def show(self, numbers, text, alpha=None):
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        for index, number in enumerate(numbers):
            xs, ys = number.points()
            axes.plot(xs, ys, label=number.name if index < 2 else "Результат")
        if alpha is not None and alpha > 0:
            axes.axhline(alpha, color="gray", linestyle=":", linewidth=1, label=f"α = {alpha:g}")
        axes.set_xlabel("x")
        axes.set_ylabel("μ(x)")
        axes.set_ylim(-0.03, 1.06)
        axes.grid(True, alpha=0.3)
        axes.legend(fontsize="small")
        resize_plot_fonts(self, self.figure)
        self.figure.tight_layout()
        self.canvas.draw()
        if alpha == 0:
            text += "\nПри α = 0 слабый срез {μ ≥ 0} — вся ось; носитель χ² неограничен справа."
        self._write_output(text)

    def calculate(self):
        try:
            a, b, alpha = self._read_input()
            result = OPERATIONS[self.sign.get()](a, b)
            cut_text = self._cut_text(result, alpha, "Срез результата")
            text = f"Результат {result.name}\n{result}\nα = {alpha:g}: {cut_text}"
            self.result = result
            self._result_key = (a.k, b.k, self.sign.get())
            log.info("Срез результата: α=%g, %s", alpha, cut_text)
            self.show([a, b, result], text, alpha)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
            self.result = None
            self._error(error)

    def compare(self):
        try:
            a, b, alpha = self._read_input()
            order = compare_alpha(a, b, alpha)
            orders = {1: "A строго больше B", -1: "A строго меньше B",
                      None: "Срезы пересекаются или касаются; строгий порядок не установлен."}
            centers = {-1: "d(A) < d(B)", 0: "d(A) = d(B)", 1: "d(A) > d(B)"}
            text = (f"α = {alpha:g}\n{self._cut_text(a, alpha)}; {self._cut_text(b, alpha)}\n"
                    f"По срезам: {orders[order]}\n"
                    f"По центрам: {centers[compare_numbers(a, b)]} "
                    f"(d(A) = {a.defuzzify():.4g}, d(B) = {b.defuzzify():.4g}).\n"
                    f"Оценки по сетке: возможность A ≥ B = {possibility(a, b):.2f}; "
                    f"необходимость A > B = {necessity(a, b):.2f}.")
            self.show([a, b], text, alpha)
        except (ValueError, TypeError, OverflowError) as error:
            self._error(error)

    def check_membership(self):
        try:
            a, b, alpha = self._read_input()
            x = float(self.x_var.get())
            numbers = [a, b] + ([self.result] if self.result is not None else [])
            lines = [f"x = {x:g}, α = {alpha:g}; проверка μ(x) ≥ α:"]
            for number in numbers:
                label = "Результат" if number is self.result else number.name
                included = number.contains(x, alpha)
                lines.append(f"{self._cut_text(number, alpha, label)} — "
                             f"{'принадлежит' if included else 'не принадлежит'}.")
            self.show(numbers, "\n".join(lines), alpha)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
            self._error(error)
