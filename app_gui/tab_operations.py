"""Вкладка «Операции»: две величины χ², операция над ними, сравнение."""
import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from fuzzylib import FuzzyNumber, chi2, possibility, necessity, compare_numbers
from app_gui.controls import NamedChoice

# Знак операции в списке -> метод класса FuzzyNumber
OPERATIONS = {
    "+": FuzzyNumber.__add__,
    "-": FuzzyNumber.__sub__,
    "*": FuzzyNumber.__mul__,
    "/": FuzzyNumber.__truediv__,
    "min": FuzzyNumber.minimum,
    "max": FuzzyNumber.maximum,
}
OPERATION_LABELS = {"+": "Сложить A + B", "-": "Вычесть A − B", "*": "Умножить A × B",
                    "/": "Разделить A / B", "min": "Минимум A и B", "max": "Максимум A и B"}


class OperationsTab(ttk.Frame):

    def __init__(self, parent):
        ttk.Frame.__init__(self, parent, padding=8)
        self.k_a = tk.StringVar(value="4")
        self.k_b = tk.StringVar(value="8")
        self.sign = tk.StringVar(value="+")

        ttk.Label(self, text="Задайте две величины → выберите действие → посмотрите результат.",
                  wraplength=880).grid(row=0, column=0, sticky="w", pady=(0, 8))
        controls = ttk.LabelFrame(self, text="1. Задать величины и действие", padding=8)
        controls.grid(row=1, column=0, sticky="ew")
        ttk.Label(controls, text="Величина A: k").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.k_a, width=8).grid(row=0, column=1, padx=(4, 16))
        ttk.Label(controls, text="Величина B: k").grid(row=0, column=2, sticky="w")
        ttk.Entry(controls, textvariable=self.k_b, width=8).grid(row=0, column=3, padx=4)
        ttk.Label(controls, text="k — число степеней свободы: задаёт форму χ². Введите число от 2.",
                  wraplength=850).grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 10))
        NamedChoice(controls, self.sign, OPERATION_LABELS, width=22).grid(
            row=2, column=0, columnspan=2, sticky="w")
        ttk.Button(controls, text="Вычислить", command=self.calculate).grid(
            row=2, column=2, padx=(12, 8), sticky="w")
        ttk.Button(controls, text="Сравнить A и B", command=self.compare).grid(
            row=2, column=3, sticky="w")
        ttk.Label(self, text="2. Результат: линии показывают степень принадлежности μ(x) от 0 до 1. "
                  "Это не вероятность.", wraplength=880).grid(row=2, column=0, sticky="w", pady=8)

        self.figure = Figure(figsize=(8, 4))
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().grid(row=3, column=0, sticky="nsew")
        self.output = tk.Text(self, height=7, wrap=tk.WORD)
        self.output.grid(row=4, column=0, sticky="ew")
        self.output.insert(tk.END, "Для первого примера оставьте k = 4 и k = 8 и нажмите «Вычислить».\n"
                           "«Сравнить A и B» покажет, какая величина больше по её центру.\n"
                           "При делении величина B не должна содержать ноль (при k = 2 деление невозможно).")
        self.output.configure(state=tk.DISABLED)
        self.rowconfigure(3, weight=1)
        self.columnconfigure(0, weight=1)

    def read_numbers(self):
        try:
            return chi2(float(self.k_a.get()), "A"), chi2(float(self.k_b.get()), "B")
        except ValueError:
            messagebox.showerror("Проверьте k", "Для A и B введите конечные числа не меньше 2.")
            return None, None

    def show(self, numbers, text):
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        for number in numbers:
            xs, ys = number.points()
            axes.plot(xs, ys, label=number.name)
        axes.set_xlabel("x")
        axes.set_ylabel("Степень принадлежности μ(x)")
        axes.grid(True)
        axes.legend()
        self.canvas.draw()
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)
        self.output.configure(state=tk.DISABLED)

    def calculate(self):
        a, b = self.read_numbers()
        if a is None:
            return
        try:
            operation = OPERATIONS[self.sign.get()]
            c = operation(a, b)
        except ZeroDivisionError as error:
            messagebox.showerror("Ошибка", str(error))
            return
        self.show([a, b, c], "%s\n%s\n%s" % (a, b, c))

    def compare(self):
        a, b = self.read_numbers()
        if a is None:
            return
        signs = {-1: "A < B", 0: "A = B", 1: "A > B"}
        text = "%s\n%s\n\nПо центрам величин: %s\n" % (a, b, signs[compare_numbers(a, b)])
        text += "Возможность A >= B: %.2f\n" % possibility(a, b)
        text += "Необходимость A > B: %.2f\n" % necessity(a, b)
        text += "Возможность — насколько допустимо A ≥ B; необходимость — насколько уверенно A > B.\n"
        text += "Обе оценки от 0 до 1; это не вероятности. Центр — одно число, обобщающее нечёткую величину."
        self.show([a, b], text)
