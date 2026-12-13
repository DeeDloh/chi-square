"""Генерация набора и кластерный анализ целых нечётких величин."""

import logging
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app_gui.controls import NamedChoice
from app_gui.theme import configure_theme, resize_plot_fonts
from fuzzylib.clustering import cluster_numbers, export_result_csv, export_result_json
from fuzzylib.generator import generate_chi2_numbers

log = logging.getLogger("fuzzylib")
CRITERIA = {"fixed": "По количеству кластеров", "threshold": "По порогу расстояния",
            "auto": "Подобрать автоматически"}
VIEWS = {"curves": "Кривые величин", "points": "Точки: k и центр"}


class ClusteringTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=8)
        configure_theme(self)
        self.numbers, self.result = [], None
        self.count_var = tk.StringVar(value="150")
        self.criterion_var = tk.StringVar(value="fixed")
        self.parameter_var = tk.StringVar(value="4")
        self.k_min = tk.StringVar(value="2")
        self.k_max = tk.StringVar(value="30")
        self.view_var = tk.StringVar(value="curves")
        self.status_var = tk.StringVar(value="Задайте набор и нажмите «Кластеризовать».")
        self._mode, self._parameters = "fixed", {"fixed": "4", "threshold": "2.5"}
        controls = ttk.LabelFrame(self, text="Набор и параметры кластеризации", padding=8)
        controls.pack(fill=tk.X)
        for column, (label, variable) in enumerate((("Число (100–300)", self.count_var),
                                                   ("k от", self.k_min), ("до", self.k_max))):
            ttk.Label(controls, text=label).grid(row=0, column=column*2, sticky="w")
            ttk.Entry(controls, textvariable=variable, width=7).grid(row=0, column=column*2+1, padx=(4, 12))
        choice = NamedChoice(controls, self.criterion_var, CRITERIA, width=28)
        choice.grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))
        choice.bind("<<ComboboxSelected>>", self._on_criterion_changed)
        self.parameter_frame = ttk.Frame(controls)
        self.parameter_frame.grid(row=1, column=3, columnspan=3, sticky="w", pady=(8, 0))
        self.parameter_label = ttk.Label(self.parameter_frame)
        self.parameter_label.pack(side=tk.LEFT)
        ttk.Entry(self.parameter_frame, textvariable=self.parameter_var, width=8).pack(side=tk.LEFT, padx=8)
        self.generate_button = ttk.Button(controls, text="Кластеризовать", style="Accent.TButton",
                                          command=self.run_clustering)
        self.generate_button.grid(row=0, column=6, rowspan=2, padx=8)
        self._on_criterion_changed()
        ttk.Label(self, textvariable=self.status_var, wraplength=900).pack(fill=tk.X, pady=8)
        row = ttk.Frame(self)
        row.pack(fill=tk.X)
        ttk.Label(row, text="График").pack(side=tk.LEFT)
        choice = NamedChoice(row, self.view_var, VIEWS, width=24)
        choice.pack(side=tk.LEFT, padx=8)
        choice.bind("<<ComboboxSelected>>", self.draw)
        ttk.Label(self, text="Цвет — кластер; жирная кривая — его представитель (медоид). "
                  "Расстояния считаются по целым величинам, по всем сохранённым α-срезам.",
                  style="Muted.TLabel", wraplength=900).pack(fill=tk.X, pady=6)
        self.figure = Figure(figsize=(8, 4), dpi=100, layout="constrained")
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        footer = ttk.Frame(self)
        footer.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        self.export_buttons = []
        for extension, exporter in (("csv", export_result_csv), ("json", export_result_json)):
            button = ttk.Button(footer, text=f"Сохранить {extension.upper()}", state=tk.DISABLED,
                                command=lambda ext=extension, fn=exporter: self.export(ext, fn))
            button.pack(side=tk.LEFT, padx=(0, 8))
            self.export_buttons.append(button)
        frame = ttk.Frame(self)
        frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        self.member_table = ttk.Treeview(frame, columns=("i", "k", "center", "cluster", "medoid"),
                                         show="headings", height=4)
        for key, title in zip(self.member_table['columns'], ("№ величины", "k", "Центр", "Кластер", "Медоид")):
            self.member_table.heading(key, text=title)
            self.member_table.column(key, anchor="center", width=100)
        self.member_table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(frame, command=self.member_table.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.member_table.configure(yscrollcommand=scroll.set)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _on_criterion_changed(self, _event=None):
        if self._mode in self._parameters:
            self._parameters[self._mode] = self.parameter_var.get()
        self._mode = self.criterion_var.get()
        if self._mode == "auto":
            self.parameter_frame.grid_remove()
        else:
            self.parameter_var.set(self._parameters[self._mode])
            self.parameter_label.configure(text="Число кластеров" if self._mode == "fixed" else "Порог расстояния")
            self.parameter_frame.grid()

    def run_clustering(self):
        try:
            numbers = generate_chi2_numbers(count=int(self.count_var.get()), k_min=float(self.k_min.get()),
                                            k_max=float(self.k_max.get()), seed=42, spread="two_groups")
            mode = self.criterion_var.get()
            if mode == "fixed":
                count = int(self.parameter_var.get())
                if not 2 <= count < len(numbers):
                    raise ValueError(f"Количество кластеров — от 2 до {len(numbers)-1}")
                options = dict(method="kmedoids", n_clusters=count)
            elif mode == "threshold":
                options = dict(method="hierarchical", distance_threshold=float(self.parameter_var.get()), n_clusters=None)
            elif mode == "auto":
                options = dict(method="hierarchical", auto_k=True, max_clusters=10)
            else:
                raise ValueError("Выберите режим кластеризации")
            result = cluster_numbers(numbers, metric="alpha_l2", random_state=42, **options)
        except (ValueError, TypeError, RuntimeError, OverflowError) as error:
            self.status_var.set(f"Ошибка: {error}")
            return
        self.numbers, self.result = numbers, result
        sizes = "; ".join(f"{c.cluster_id}: {c.size}" for c in result.clusters)
        self.status_var.set(f"Величин: {len(numbers)}. Кластеров: {result.n_clusters}. Размеры (кластер: число): {sizes}")
        self.member_table.delete(*self.member_table.get_children())
        for cluster in result.clusters:
            for i, number in zip(cluster.indices, cluster.members):
                self.member_table.insert("", tk.END, iid=str(i), values=(
                    i+1, f"{number.k:.6g}", f"{number.defuzzify():.6g}", cluster.cluster_id,
                    "Да" if i == cluster.medoid_index else ""))
        for button in self.export_buttons:
            button.configure(state=tk.NORMAL)
        self.draw()

    def draw(self, _event=None):
        if self.result is None:
            return
        self.axes.clear()
        for index, cluster in enumerate(self.result.clusters):
            color = colormaps['turbo'](index / max(1, self.result.n_clusters-1))
            label = str(cluster.cluster_id) if self.result.n_clusters <= 8 else None
            if self.view_var.get() == 'curves':
                for position, (i, number) in enumerate(zip(cluster.indices, cluster.members)):
                    self.axes.plot(*number.points(), color=color,
                                   linewidth=2 if i == cluster.medoid_index else .7,
                                   alpha=.9 if i == cluster.medoid_index else .4,
                                   label=label if position == 0 else None)
            else:
                self.axes.scatter([n.k for n in cluster.members], [n.defuzzify() for n in cluster.members],
                                  color=color, s=22, label=label)
        self.axes.set(xlabel="x" if self.view_var.get() == 'curves' else "Параметр k",
                      ylabel="μ(x)" if self.view_var.get() == 'curves' else "Центр величины")
        self.axes.grid(alpha=.25)
        if self.result.n_clusters <= 8:
            self.axes.legend(title="Кластер")
        resize_plot_fonts(self, self.figure)
        self.canvas.draw()

    def export(self, extension, exporter):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=f".{extension}",
                                           filetypes=((extension.upper(), f"*.{extension}"),))
        if path:
            try:
                exporter(self.result, path)
                self.status_var.set(f"Сохранено: {path}")
                log.info("Экспорт кластеризации: %s", path)
            except (OSError, ValueError, TypeError) as error:
                self.status_var.set(f"Ошибка сохранения: {error}")
