"""Вкладка «Операции»: две величины χ², операция над ними, сравнение."""
import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from fuzzylib import FuzzyNumber, chi2, possibility, necessity, compare_numbers

# Знак операции в списке -> метод класса FuzzyNumber
OPERATIONS = {
    "+": FuzzyNumber.__add__,
    "-": FuzzyNumber.__sub__,
    "*": FuzzyNumber.__mul__,
    "/": FuzzyNumber.__truediv__,
    "min": FuzzyNumber.minimum,
    "max": FuzzyNumber.maximum,
}


class OperationsTab(ttk.Frame):

    def __init__(self, parent):
        ttk.Frame.__init__(self, parent, padding=8)
        self.k_a = tk.StringVar(value="4")
        self.k_b = tk.StringVar(value="8")
        self.sign = tk.StringVar(value="+")

        ttk.Label(self, text="k для A:").grid(row=0, column=0)
        ttk.Entry(self, textvariable=self.k_a, width=8).grid(row=0, column=1)
        ttk.Label(self, text="k для B:").grid(row=0, column=2)
        ttk.Entry(self, textvariable=self.k_b, width=8).grid(row=0, column=3)
        ttk.Combobox(self, textvariable=self.sign, values=list(OPERATIONS),
                     state="readonly", width=5).grid(row=0, column=4)
        ttk.Button(self, text="Вычислить", command=self.calculate).grid(row=0, column=5)
        ttk.Button(self, text="Сравнить", command=self.compare).grid(row=0, column=6, sticky="w")

        self.figure = Figure(figsize=(8, 4))
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().grid(row=1, column=0, columnspan=7, sticky="nsew")
        self.output = tk.Text(self, height=8)
        self.output.grid(row=2, column=0, columnspan=7, sticky="ew")
        self.rowconfigure(1, weight=1)
        self.columnconfigure(6, weight=1)

    def read_numbers(self):
        try:
            return chi2(float(self.k_a.get()), "A"), chi2(float(self.k_b.get()), "B")
        except ValueError:
            messagebox.showerror("Ошибка", "k должно быть числом не меньше 2")
            return None, None

    def show(self, numbers, text):
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        for number in numbers:
            xs, ys = number.points()
            axes.plot(xs, ys, label=number.name)
        axes.set_xlabel("x")
        axes.set_ylabel("μ(x)")
        axes.grid(True)
        axes.legend()
        self.canvas.draw()
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)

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
        text = "%s\n%s\n\nПо чётким значениям: %s\n" % (a, b, signs[compare_numbers(a, b)])
        text += "Возможность A >= B: %.2f\n" % possibility(a, b)
        text += "Необходимость A > B: %.2f\n" % necessity(a, b)
        self.show([a, b], text)
