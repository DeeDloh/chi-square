"""Минимальный GUI: три режима кластеризации и сохранение результата."""

import logging
import math
import operator
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app_gui.controls import NamedChoice
from fuzzylib.clustering import cluster_numbers, export_result_csv, export_result_json
from fuzzylib.generator import generate_chi2_numbers

log = logging.getLogger("fuzzylib")
# Второстепенные параметры остаются доступны через API библиотеки и CLI.
GENERATION_DEFAULTS = dict(k_min=2.0, k_max=30.0, seed=42, spread="two_groups")
CLUSTERING_DEFAULTS = dict(metric="alpha_l2", random_state=42, linkage_method="average")
AUTO_MAX_CLUSTERS = 10
CRITERION_LABELS = {"fixed": "По количеству кластеров", "threshold": "По порогу расстояния",
                    "auto": "Подобрать автоматически"}
PLOT_FILTER_LABELS = {
    "all": "Все величины",
    "k_gt": "k > N",
    "k_lt": "k < N",
    "center_gt": "Центр > N",
    "center_lt": "Центр < N",
    "size_gt": "Размер кластера > N",
    "size_lt": "Размер кластера < N",
}


def visible_members(cluster, mode="all", threshold=None):
    """Выбирает отображаемых участников, сохраняя исходный состав кластера."""
    if mode == "all":
        return cluster.members
    if mode not in PLOT_FILTER_LABELS:
        raise ValueError("Выберите фильтр графика")
    try:
        threshold = float(threshold)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Порог N должен быть конечным числом") from None
    if not math.isfinite(threshold):
        raise ValueError("Порог N должен быть конечным числом")
    comparison = operator.gt if mode.endswith("_gt") else operator.lt
    if mode.startswith("size_"):
        return cluster.members if comparison(cluster.size, threshold) else ()
    if mode.startswith("k_"):
        return tuple(number for number in cluster.members
                     if number.k is not None and comparison(number.k, threshold))
    return tuple(number for number in cluster.members
                 if comparison(number.defuzzify(), threshold))


class ClusteringTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=8)
        self.numbers = []
        self.result = None
        self.count_var = tk.StringVar(value="150")
        self.criterion_var = tk.StringVar(value="fixed")
        self.parameter_var = tk.StringVar(value="4")
        self._mode = "fixed"
        self._parameters = {"fixed": "4", "threshold": "2.5"}
        self.status_var = tk.StringVar(value="Выберите режим и запустите расчёт.")
        self.plot_filter_var = tk.StringVar(value="all")
        self.plot_threshold_var = tk.StringVar(value="10")
        self.plot_status_var = tk.StringVar()

        controls = ttk.Frame(self)
        controls.pack(fill=tk.X)
        ttk.Label(controls, text="Количество (100–300)").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.count_var, width=7).grid(row=0, column=1, padx=(4, 12))
        choice = NamedChoice(controls, self.criterion_var, CRITERION_LABELS, width=28)
        choice.grid(row=0, column=2, sticky="w")
        choice.bind("<<ComboboxSelected>>", self._on_criterion_changed)
        self.parameter_frame = ttk.Frame(controls)
        self.parameter_frame.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.parameter_label = ttk.Label(self.parameter_frame)
        self.parameter_label.pack(side=tk.LEFT)
        ttk.Entry(self.parameter_frame, textvariable=self.parameter_var, width=8).pack(side=tk.LEFT, padx=8)
        ttk.Button(controls, text="Сгенерировать и кластеризовать", command=self.run_clustering).grid(
            row=1, column=2, sticky="w", pady=(8, 0))
        self._update_criterion_controls()
        ttk.Label(self, textvariable=self.status_var, wraplength=850).pack(fill=tk.X, pady=6)

        plot_controls = ttk.Frame(self)
        plot_controls.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(plot_controls, text="На графике").pack(side=tk.LEFT)
        self.plot_filter_choice = NamedChoice(
            plot_controls, self.plot_filter_var, PLOT_FILTER_LABELS, width=23,
            state=tk.DISABLED)
        self.plot_filter_choice.pack(side=tk.LEFT, padx=8)
        self.plot_filter_choice.bind("<<ComboboxSelected>>", self._on_plot_filter_changed)
        ttk.Label(plot_controls, text="N").pack(side=tk.LEFT)
        self.plot_threshold_entry = ttk.Entry(
            plot_controls, textvariable=self.plot_threshold_var, width=8, state=tk.DISABLED)
        self.plot_threshold_entry.pack(side=tk.LEFT, padx=8)
        self.plot_threshold_entry.bind("<Return>", self.apply_plot_filter)
        self.plot_apply_button = ttk.Button(
            plot_controls, text="Показать", command=self.apply_plot_filter, state=tk.DISABLED)
        self.plot_apply_button.pack(side=tk.LEFT)
        ttk.Label(self, textvariable=self.plot_status_var, wraplength=850).pack(fill=tk.X)

        self.figure = Figure(figsize=(8, 3.5), dpi=100, layout="constrained")
        self.axes = self.figure.add_subplot(111)
        self.axes.set_xlabel("Параметр k")
        self.axes.set_ylabel("Центр величины")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        output_frame = ttk.Frame(self)
        self.output = tk.Text(output_frame, height=4, wrap=tk.WORD, state=tk.DISABLED)
        self.output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(output_frame, command=self.output.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.output.configure(yscrollcommand=scrollbar.set)
        exports = ttk.Frame(self)
        exports.pack(side=tk.BOTTOM, fill=tk.X)
        self.export_csv_button = ttk.Button(exports, text="Сохранить CSV", command=self.export_csv,
                                            state=tk.DISABLED)
        self.export_csv_button.pack(side=tk.LEFT, padx=(0, 8))
        self.export_json_button = ttk.Button(exports, text="Сохранить JSON", command=self.export_json,
                                             state=tk.DISABLED)
        self.export_json_button.pack(side=tk.LEFT)
        # Нижние элементы получают место прежде графика, в том числе при
        # крупном системном шрифте и наличии панели фильтрации.
        output_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=6)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _on_criterion_changed(self, _event=None):
        self._update_criterion_controls()

    def _update_criterion_controls(self):
        if self._mode in self._parameters:
            self._parameters[self._mode] = self.parameter_var.get()
        self._mode = self.criterion_var.get()
        if self._mode == "auto":
            self.parameter_frame.grid_remove()
        else:
            self.parameter_var.set(self._parameters[self._mode])
            self.parameter_label.configure(text="Кластеров" if self._mode == "fixed" else "Порог расстояния")
            self.parameter_frame.grid()

    def _write_output(self, text):
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)
        self.output.configure(state=tk.DISABLED)

    def _on_plot_filter_changed(self, _event=None):
        self.plot_threshold_entry.configure(
            state=tk.DISABLED if self.plot_filter_var.get() == "all" else tk.NORMAL)
        self.apply_plot_filter()

    def apply_plot_filter(self, _event=None):
        if self.result is None:
            return
        mode = self.plot_filter_var.get()
        try:
            selected = [(cluster, visible_members(cluster, mode, self.plot_threshold_var.get()))
                        for cluster in self.result.clusters]
        except ValueError as error:
            self.plot_status_var.set(f"Ошибка фильтра: {error}")
            return
        self._draw_clusters(self.result, selected)

    def run_clustering(self):
        try:
            try:
                count = int(self.count_var.get())
            except ValueError:
                raise ValueError("Количество величин — целое число от 100 до 300") from None
            if not 100 <= count <= 300:
                raise ValueError("Количество величин — целое число от 100 до 300")
            mode = self.criterion_var.get()
            options = dict(CLUSTERING_DEFAULTS)
            if mode == "fixed":
                try:
                    clusters = int(self.parameter_var.get())
                except ValueError:
                    raise ValueError("Количество кластеров должно быть целым числом") from None
                if not 2 <= clusters < count:
                    raise ValueError(f"Количество кластеров — от 2 до {count - 1}")
                options.update(method="kmedoids", n_clusters=clusters)
            elif mode == "threshold":
                try:
                    threshold = float(self.parameter_var.get())
                except ValueError:
                    raise ValueError("Введите неотрицательный порог расстояния") from None
                if not math.isfinite(threshold) or threshold < 0:
                    raise ValueError("Порог — конечное неотрицательное число")
                options.update(method="hierarchical", n_clusters=None, distance_threshold=threshold)
            elif mode == "auto":
                options.update(method="hierarchical", auto_k=True, max_clusters=AUTO_MAX_CLUSTERS)
            else:
                raise ValueError("Выберите режим кластеризации")
            numbers = generate_chi2_numbers(count=count, **GENERATION_DEFAULTS)
            result = cluster_numbers(numbers, **options)
        except (ValueError, TypeError, RuntimeError, OverflowError) as error:
            self.status_var.set(f"Ошибка: {error}")
            log.info("Ошибка кластеризации: %s", error)
            return
        self.numbers, self.result = numbers, result
        self.export_csv_button.configure(state=tk.NORMAL)
        self.export_json_button.configure(state=tk.NORMAL)
        self.plot_filter_choice.configure(state="readonly")
        self.plot_apply_button.configure(state=tk.NORMAL)
        self.status_var.set(f"Готово: {count} величин, кластеров — {result.n_clusters}.")
        # Даже при ошибочном N не оставляем график от предыдущего набора.
        if self.plot_filter_var.get() != "all":
            self._draw_clusters(result)
        self._on_plot_filter_changed()
        self._show_result(result)

    def _draw_clusters(self, result, selected=None):
        if selected is None:
            selected = [(cluster, cluster.members) for cluster in result.clusters]
        visible_clusters = sum(bool(members) for _, members in selected)
        visible_count = sum(len(members) for _, members in selected)
        self.axes.clear()
        for index, (cluster, members) in enumerate(selected):
            if not members:
                continue
            self.axes.scatter(
                [number.k for number in members],
                [number.defuzzify() for number in members],
                color=colormaps["turbo"](index / max(1, result.n_clusters - 1)), s=22, alpha=0.8,
                label=f"{cluster.cluster_id}" if visible_clusters <= 8 else None)
        self.axes.set_xlabel("Параметр k")
        self.axes.set_ylabel("Центр величины")
        self.axes.grid(True, alpha=0.25)
        if visible_clusters and visible_clusters <= 8:
            self.axes.legend(title="Кластер", fontsize="small", title_fontsize="small")
        if not visible_count:
            self.axes.text(.5, .5, "Нет величин, удовлетворяющих фильтру",
                           transform=self.axes.transAxes, ha="center", va="center", fontsize=10)
        self.plot_status_var.set(
            f"Показано величин: {visible_count} из {len(result.labels)}; "
            f"кластеров: {visible_clusters} из {result.n_clusters}.")
        self.canvas.draw()

    def _show_result(self, result):
        sizes = "; ".join(f"{cluster.cluster_id}: {cluster.size}" for cluster in result.clusters)
        self._write_output(f"Кластеров: {result.n_clusters}. Размеры (номер: элементов):\n{sizes}")

    def _export(self, extension, exporter):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=f".{extension}",
                                            filetypes=((extension.upper(), f"*.{extension}"),))
        if not path:
            return
        try:
            exporter(self.result, path)
        except (OSError, TypeError, ValueError) as error:
            self.status_var.set(f"Ошибка сохранения: {error}")
            return
        self.status_var.set(f"Сохранено: {path}")
        log.info("Экспорт %s: %s", extension, path)

    def export_csv(self):
        self._export("csv", export_result_csv)

    def export_json(self):
        self._export("json", export_result_json)
