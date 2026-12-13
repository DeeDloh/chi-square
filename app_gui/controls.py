"""Выбор пользовательской подписи с сохранением машинного значения."""

import tkinter as tk
from tkinter import ttk


class NamedChoice(ttk.Combobox):
    """choices: {машинное значение: подпись}."""

    def __init__(self, master, variable, choices, **kwargs):
        if not choices or len(set(choices.values())) != len(choices):
            raise ValueError("Варианты должны иметь уникальные подписи")
        self.variable = variable
        self._choices = dict(choices)
        self._keys_by_label = {label: key for key, label in choices.items()}
        self._display_variable = tk.StringVar(master=master)
        kwargs.setdefault("state", "readonly")
        super().__init__(master, textvariable=self._display_variable,
                         values=list(choices.values()), **kwargs)
        self._display_trace = self._display_variable.trace_add("write", self._on_display_change)
        self._value_trace = variable.trace_add("write", self._on_value_change)
        self._on_value_change()

    def _on_display_change(self, *_):
        key = self._keys_by_label.get(self._display_variable.get())
        if key is not None and key != self.variable.get():
            self.variable.set(key)

    def _on_value_change(self, *_):
        label = self._choices.get(self.variable.get())
        if label is not None and label != self._display_variable.get():
            self._display_variable.set(label)

    def destroy(self):
        self._display_variable.trace_remove("write", self._display_trace)
        self.variable.trace_remove("write", self._value_trace)
        super().destroy()
