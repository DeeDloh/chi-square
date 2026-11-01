"""Главное окно программы. Запуск из корня проекта: python -m app_gui.main"""
import logging
import tkinter as tk
from tkinter import ttk

from app_gui.tab_operations import OperationsTab


def main():
    # Журнал: все действия библиотеки fuzzylib пишутся в файл fuzzy.log
    logging.basicConfig(filename="fuzzy.log", level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s  %(message)s")

    root = tk.Tk()
    root.title("Нечёткие величины χ²")
    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True)
    notebook.add(OperationsTab(notebook), text="Операции")
    # Роль B добавит сюда вкладку кластерного анализа
    root.mainloop()


if __name__ == "__main__":
    main()
