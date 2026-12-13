import logging
import tkinter as tk
from tkinter import simpledialog, ttk

from app_gui.tab_clustering import ClusteringTab
from app_gui.tab_operations import OperationsTab
from app_gui.tab_sections import SectionsTab
from app_gui.theme import configure_theme, resize_plot_fonts, set_font_size


def add_font_menu(root, tabs):
    def choose_size():
        size = simpledialog.askinteger("Размер шрифта", "Размер текста (8–24):",
                                       initialvalue=root.font_size, minvalue=8, maxvalue=24, parent=root)
        if size is not None:
            set_font_size(root, size)
            for tab in tabs:
                resize_plot_fonts(root, tab.figure)
                tab.canvas.draw_idle()

    menu = tk.Menu(root, tearoff=False)
    view = tk.Menu(menu, tearoff=False)
    view.add_command(label="Размер шрифта…", command=choose_size)
    menu.add_cascade(label="Вид", menu=view)
    root.configure(menu=menu)


def main() -> None:
    logging.basicConfig(
        filename="fuzzy.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s  %(message)s",
    )

    root = tk.Tk()
    root.title("Нечёткие величины χ² — операции и кластеризация")
    configure_theme(root)
    root.geometry("1200x800")
    root.minsize(950, 650)

    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True)
    clustering = ClusteringTab(notebook)
    tabs = (OperationsTab(notebook), clustering,
            SectionsTab(notebook, get_cluster_numbers=lambda: clustering.numbers))
    for tab, title in zip(tabs, ("Операции", "Кластеризация", "Величины и срезы")):
        notebook.add(tab, text=title)
    add_font_menu(root, tabs)

    root.mainloop()


if __name__ == "__main__":
    main()
