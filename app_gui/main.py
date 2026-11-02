"""Главное окно приложения. Запуск из корня: python -m app_gui.main"""

import logging
import tkinter as tk
from tkinter import ttk

from app_gui.tab_clustering import ClusteringTab
from app_gui.tab_operations import OperationsTab


def main() -> None:
    logging.basicConfig(
        filename="fuzzy.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s  %(message)s",
    )

    root = tk.Tk()
    root.title("Нечёткие величины χ² — операции и кластеризация")
    root.geometry("1200x850")
    root.minsize(950, 700)

    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True)
    notebook.add(OperationsTab(notebook), text="Операции")
    notebook.add(ClusteringTab(notebook), text="Генерация и кластеризация")

    root.mainloop()


if __name__ == "__main__":
    main()
