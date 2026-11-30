
"""Переиспользуемые элементы управления Tkinter."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from collections.abc import Mapping


class NamedChoice(ttk.Combobox):
    """Combobox с пользовательскими подписями и машинными значениями.

    choices задаётся в формате:
    {"значение": "отображаемая подпись"}.
    """

    def __init__(
        self,
        master: tk.Misc,
        variable: tk.StringVar,
        choices: Mapping[str, str],
        **kwargs,
    ) -> None:
        if not choices:
            raise ValueError("Необходимо передать варианты")

        if len(set(choices.values())) != len(choices):
            raise ValueError("Подписи должны быть уникальными")

        self.variable = variable
        self._choices = dict(choices)
        self._keys_by_label = {
            label: key for key, label in self._choices.items()
        }

        self._display_variable = tk.StringVar(master=master)
        self._syncing = False

        kwargs.setdefault("state", "readonly")

        super().__init__(
            master,
            textvariable=self._display_variable,
            values=list(self._choices.values()),
            **kwargs,
        )

        self._display_trace = self._display_variable.trace_add(
            "write", self._on_display_change
        )
        self._value_trace = self.variable.trace_add(
            "write", self._on_value_change
        )

        self._on_value_change()

    def _on_display_change(self, *_):
        if self._syncing:
            return

        key = self._keys_by_label.get(self._display_variable.get())

        if key is None:
            return

        self._syncing = True
        try:
            self.variable.set(key)
        finally:
            self._syncing = False

    def _on_value_change(self, *_):
        if self._syncing:
            return

        label = self._choices.get(self.variable.get())

        if label is None:
            return

        self._syncing = True
        try:
            self._display_variable.set(label)
        finally:
            self._syncing = False

    def destroy(self):
        try:
            self._display_variable.trace_remove(
                "write", self._display_trace
            )
            self.variable.trace_remove("write", self._value_trace)
        except tk.TclError:
            pass

        super().destroy()
