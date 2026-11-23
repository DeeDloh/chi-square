"""Вкладка генерации набора и кластерного анализа."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from fuzzylib.clustering import (
    ClusteringResult,
    cluster_numbers,
    export_result_csv,
    export_result_json,
)
from fuzzylib.generator import generate_chi2_numbers
from app_gui.controls import NamedChoice

SPREAD_LABELS = {
    "uniform": "Равномерно",
    "narrow": "Близко к середине",
    "wide": "Широкий разброс",
    "two_groups": "Две группы",
}
METHOD_LABELS = {"kmedoids": "По представителям (K-Medoids)",
                 "hierarchical": "Последовательное объединение"}
METRIC_LABELS = {
    "l1": "По площади между графиками (L1)",
    "l2": "По различию графиков (L2)",
    "alpha_l1": "По границам интервалов (L1)",
    "alpha_l2": "По границам интервалов (L2)",
    "hamming": "Среднее различие принадлежности",
}
CRITERION_LABELS = {"fixed": "Задать число групп", "auto": "Подобрать автоматически",
                    "threshold": "По порогу расстояния"}
LINKAGE_LABELS = {"single": "По ближайшим объектам", "complete": "По самым далёким объектам",
                  "average": "Среднее по всем парам", "weighted": "Среднее между группами"}


class ClusteringTab(ttk.Frame):
    """GUI для генерации и кластеризации нечётких величин."""

    def __init__(self, parent: tk.Misc):
        super().__init__(parent, padding=8)
        self.numbers = []
        self.result: ClusteringResult | None = None

        self.count_var = tk.StringVar(value="150")
        self.k_min_var = tk.StringVar(value="2")
        self.k_max_var = tk.StringVar(value="30")
        self.seed_var = tk.StringVar(value="42")
        self.spread_var = tk.StringVar(value="uniform")

        self.method_var = tk.StringVar(value="kmedoids")
        self.metric_var = tk.StringVar(value="l2")
        self.criterion_var = tk.StringVar(value="fixed")
        self.clusters_var = tk.StringVar(value="4")
        self.max_clusters_var = tk.StringVar(value="10")
        self.threshold_var = tk.StringVar(value="1.0")
        self.linkage_var = tk.StringVar(value="average")
        self.status_var = tk.StringVar(value="Сначала сгенерируйте набор нечётких величин.")

        self._build_controls()
        self._build_visualization()
        self._update_criterion_controls()

    def _build_controls(self) -> None:
        ttk.Label(
            self, text="Создайте набор → разделите похожие величины на группы → сохраните результат.",
            wraplength=880,
        ).pack(anchor="w", pady=(0, 8))
        generation = ttk.LabelFrame(self, text="1. Создать набор величин", padding=8)
        generation.pack(fill=tk.X, pady=(0, 8))
        fields = (("Количество (100–300)", self.count_var),
                  ("Параметр k: от", self.k_min_var), ("до", self.k_max_var))
        for column, (label, variable) in enumerate(fields):
            ttk.Label(generation, text=label).grid(row=0, column=column * 2, sticky="w")
            ttk.Entry(generation, textvariable=variable, width=7).grid(
                row=0, column=column * 2 + 1, sticky="w", padx=(4, 12))
        ttk.Label(generation, text="Распределение k").grid(row=1, column=0, sticky="w", pady=(8, 0))
        NamedChoice(generation, self.spread_var, SPREAD_LABELS, width=20).grid(
            row=1, column=1, columnspan=3, sticky="w", padx=(4, 12), pady=(8, 0))
        ttk.Button(generation, text="Создать набор", command=self.generate).grid(
            row=1, column=4, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(generation, text="k задаёт форму величины χ²; допустимы значения от 2.",
                  wraplength=850).grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))

        clustering = ttk.LabelFrame(self, text="2. Разделить на группы", padding=8)
        clustering.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(clustering, text="Как выбрать число групп").grid(row=0, column=0, sticky="w")
        criterion_combo = NamedChoice(clustering, self.criterion_var, CRITERION_LABELS, width=28)
        criterion_combo.grid(row=0, column=1, sticky="w", padx=(8, 12))
        criterion_combo.bind("<<ComboboxSelected>>", self._on_criterion_changed)
        self.criterion_fields = {}
        for code, label, variable, attribute in (
            ("fixed", "Сколько групп", self.clusters_var, "clusters_entry"),
            ("auto", "Проверять до … групп", self.max_clusters_var, "max_clusters_entry"),
            ("threshold", "Порог расстояния", self.threshold_var, "threshold_entry"),
        ):
            frame = ttk.Frame(clustering)
            frame.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
            ttk.Label(frame, text=label).pack(side=tk.LEFT)
            entry = ttk.Entry(frame, textvariable=variable, width=8)
            entry.pack(side=tk.LEFT, padx=8)
            setattr(self, attribute, entry)
            self.criterion_fields[code] = frame
        self.criterion_hint = tk.StringVar()
        ttk.Label(clustering, textvariable=self.criterion_hint, wraplength=850).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.run_button = ttk.Button(clustering, text="Разделить на группы",
                                     command=self.run_clustering, state=tk.DISABLED)
        self.run_button.grid(row=0, column=2, rowspan=2, sticky="w")

        self.advanced_visible = tk.BooleanVar(value=False)
        ttk.Checkbutton(clustering, text="Дополнительные настройки", variable=self.advanced_visible,
                        command=self._toggle_advanced).grid(
                            row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.advanced = ttk.Frame(clustering)
        self.advanced.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        choices = (("Алгоритм", self.method_var, METHOD_LABELS, "method_combo"),
                   ("Как измерять различие", self.metric_var, METRIC_LABELS, "metric_combo"),
                   ("Как объединять группы", self.linkage_var, LINKAGE_LABELS, "linkage_combo"))
        for row, (label, variable, labels, attribute) in enumerate(choices):
            ttk.Label(self.advanced, text=label).grid(row=row, column=0, sticky="w", pady=2)
            combo = NamedChoice(self.advanced, variable, labels, width=38)
            combo.grid(row=row, column=1, sticky="w", padx=8, pady=2)
            setattr(self, attribute, combo)
        self.method_combo.bind("<<ComboboxSelected>>", self._on_method_changed)
        ttk.Label(self.advanced, text="Номер случайного набора").grid(row=3, column=0, sticky="w")
        ttk.Entry(self.advanced, textvariable=self.seed_var, width=10).grid(
            row=3, column=1, sticky="w", padx=8)
        ttk.Label(self.advanced, text="Одинаковый номер и параметры повторяют результат. "
                  "Пустое поле — новый случайный набор.", wraplength=800).grid(
                      row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.advanced.grid_remove()

        export = ttk.Frame(self)
        export.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(export, text="3. Сохранить результат").pack(side=tk.LEFT, padx=(0, 12))
        self.export_csv_button = ttk.Button(export, text="Таблица CSV", command=self.export_csv,
                                            state=tk.DISABLED)
        self.export_csv_button.pack(side=tk.LEFT, padx=(0, 8))
        self.export_json_button = ttk.Button(export, text="Полные данные JSON", command=self.export_json,
                                             state=tk.DISABLED)
        self.export_json_button.pack(side=tk.LEFT)
        ttk.Label(self, textvariable=self.status_var, anchor="w", wraplength=880).pack(
            fill=tk.X, pady=(0, 6))

    def _toggle_advanced(self) -> None:
        if self.advanced_visible.get():
            self.advanced.grid()
        else:
            self.advanced.grid_remove()

    def _build_visualization(self) -> None:
        content = ttk.Panedwindow(self, orient=tk.VERTICAL)
        content.pack(fill=tk.BOTH, expand=True)

        graph_frame = ttk.Frame(content)
        output_frame = ttk.Frame(content)
        content.add(graph_frame, weight=4)
        content.add(output_frame, weight=1)

        self.figure = Figure(figsize=(9, 4.5), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.axes.set_title("Кластеры ещё не построены")
        self.axes.set_xlabel("Параметр k")
        self.axes.set_ylabel("Центр нечёткой величины")
        self.axes.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.figure, master=graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.output = tk.Text(output_frame, height=9, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(output_frame, orient=tk.VERTICAL, command=self.output.yview)
        self.output.configure(yscrollcommand=scrollbar.set)
        self.output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.output.insert(tk.END, "Результаты кластеризации будут показаны здесь.\n")
        self.output.configure(state=tk.DISABLED)

    def _on_criterion_changed(self, _event=None) -> None:
        self._update_criterion_controls()

    def _on_method_changed(self, _event=None) -> None:
        if self.criterion_var.get() != "threshold":
            self.linkage_combo.configure(
                state="readonly" if self.method_var.get() == "hierarchical" else tk.DISABLED
            )

    def _update_criterion_controls(self) -> None:
        criterion = self.criterion_var.get()
        for code, frame in self.criterion_fields.items():
            if code == criterion:
                frame.grid()
            else:
                frame.grid_remove()
        hints = {
            "fixed": "Укажите число групп от 2 до количества объектов минус 1.",
            "auto": "Программа сравнит варианты от 2 групп до указанного предела и выберет лучший по силуэту.",
            "threshold": "Чем больше порог, тем легче объединяются группы. Используется последовательное объединение.",
        }
        self.criterion_hint.set(hints[criterion])
        if criterion == "threshold":
            self.method_var.set("hierarchical")
            self.method_combo.configure(state=tk.DISABLED)
            self.linkage_combo.configure(state="readonly")
        else:
            self.method_combo.configure(state="readonly")
            self._on_method_changed()

    def generate(self) -> None:
        try:
            count = int(self.count_var.get())
            k_min = float(self.k_min_var.get())
            k_max = float(self.k_max_var.get())
            seed_text = self.seed_var.get().strip()
            seed = int(seed_text) if seed_text else None
            numbers = generate_chi2_numbers(
                count=count,
                k_min=k_min,
                k_max=k_max,
                seed=seed,
                spread=self.spread_var.get(),
            )
        except (ValueError, TypeError) as error:
            messagebox.showerror("Ошибка генерации", str(error))
            return

        self.numbers = numbers
        self.run_button.configure(state=tk.NORMAL)
        self.result = None
        self.export_csv_button.configure(state=tk.DISABLED)
        self.export_json_button.configure(state=tk.DISABLED)
        self.status_var.set(
            f"Создано {len(numbers)} величин. Теперь нажмите «Разделить на группы»."
        )
        self.axes.clear()
        self.axes.set_title("Сгенерированный набор")
        self.axes.set_xlabel("Параметр k")
        self.axes.set_ylabel("Центр нечёткой величины")
        self.axes.scatter(
            [number.k for number in numbers],
            [number.defuzzify() for number in numbers],
            alpha=0.7,
            s=24,
        )
        self.axes.grid(True, alpha=0.3)
        self.canvas.draw()
        self._write_output(
            "Набор успешно сгенерирован.\n"
            f"Количество: {len(numbers)}\n"
            f"Диапазон k: [{min(number.k for number in numbers):.3f}; "
            f"{max(number.k for number in numbers):.3f}]\n"
            f"Распределение k: {SPREAD_LABELS[self.spread_var.get()]}\n"
            f"Номер случайного набора: {seed if seed is not None else 'случайный'}\n"
        )

    def run_clustering(self) -> None:
        if not self.numbers:
            messagebox.showwarning("Нет данных", "Сначала сгенерируйте набор величин.")
            return

        try:
            criterion = self.criterion_var.get()
            method = self.method_var.get()
            options = {
                "numbers": self.numbers,
                "method": method,
                "metric": self.metric_var.get(),
                "random_state": int(self.seed_var.get()) if self.seed_var.get().strip() else None,
                "linkage_method": self.linkage_var.get(),
            }

            if criterion == "fixed":
                options["n_clusters"] = int(self.clusters_var.get())
            elif criterion == "auto":
                options["auto_k"] = True
                options["max_clusters"] = int(self.max_clusters_var.get())
            elif criterion == "threshold":
                options["method"] = "hierarchical"
                options["n_clusters"] = None
                options["distance_threshold"] = float(self.threshold_var.get())
            else:
                raise ValueError("Неизвестный критерий кластеризации")

            result = cluster_numbers(**options)
        except (ValueError, TypeError, RuntimeError) as error:
            messagebox.showerror("Ошибка кластеризации", str(error))
            return

        self.result = result
        self.export_csv_button.configure(state=tk.NORMAL)
        self.export_json_button.configure(state=tk.NORMAL)
        self.status_var.set(
            f"Готово: {len(self.numbers)} объектов распределены по {result.n_clusters} кластерам."
        )
        self._draw_clusters(result)
        self._show_result(result)

    def _draw_clusters(self, result: ClusteringResult) -> None:
        self.axes.clear()
        for cluster in result.clusters:
            xs = [number.k if number.k is not None else number.defuzzify() for number in cluster.members]
            ys = [number.defuzzify() for number in cluster.members]
            self.axes.scatter(xs, ys, s=28, alpha=0.7, label=f"Кластер {cluster.cluster_id}")
            self.axes.scatter(
                [cluster.medoid.k if cluster.medoid.k is not None else cluster.medoid.defuzzify()],
                [cluster.medoid.defuzzify()],
                marker="*",
                s=180,
                edgecolors="black",
                linewidths=0.7,
            )

        self.axes.set_title("Группы похожих величин; звёздочка — представитель группы")
        self.axes.set_xlabel("Параметр k")
        self.axes.set_ylabel("Центр нечёткой величины")
        self.axes.grid(True, alpha=0.3)
        self.axes.legend(loc="best", fontsize="small")
        self.figure.tight_layout()
        self.canvas.draw()

    def _show_result(self, result: ClusteringResult) -> None:
        upper = result.distance_matrix[np.triu_indices(len(result.labels), k=1)]
        silhouette = (
            "не определён" if result.silhouette_score is None else f"{result.silhouette_score:.4f}"
        )
        lines = [
            "РЕЗУЛЬТАТ КЛАСТЕРИЗАЦИИ",
            f"Алгоритм: {METHOD_LABELS[result.method]}",
            f"Измерение различия: {METRIC_LABELS[result.metric]}",
            f"Количество кластеров: {result.n_clusters}",
            f"Расстояния между объектами: медиана {np.median(upper):.4f}, "
            f"максимум {np.max(upper):.4f} (ориентир для порога)",
            f"Качество разделения (силуэт): {silhouette}",
            "Силуэт от −1 до 1: ближе к 1 — группы лучше отделены друг от друга.",
            "На графике каждый цвет — группа, звёздочка — её типичный объект (медоид).",
            f"Инерция (сумма расстояний до медоидов): {result.inertia:.4f}",
            f"Среднее внутрикластерное расстояние: {result.mean_intra_cluster_distance:.4f}",
            "Среднее расстояние между медоидами: "
            + (
                "не определено" if result.mean_inter_cluster_distance is None
                else f"{result.mean_inter_cluster_distance:.4f}"
            ),
            "",
        ]
        for cluster in result.clusters:
            lines.append(
                f"Кластер {cluster.cluster_id}: {cluster.size} объектов; "
                f"представитель = {cluster.medoid.name}; "
                + (f"k = {cluster.medoid.k:.3f}; " if cluster.medoid.k is not None else "")
                + f"центр = {cluster.medoid.defuzzify():.3f}"
            )
        self._write_output("\n".join(lines) + "\n")

    def _write_output(self, text: str) -> None:
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)
        self.output.configure(state=tk.DISABLED)

    def export_csv(self) -> None:
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(
            title="Экспорт кластеров в CSV",
            defaultextension=".csv",
            filetypes=(("CSV", "*.csv"), ("Все файлы", "*.*")),
        )
        if not path:
            return
        try:
            export_result_csv(self.result, path)
        except OSError as error:
            messagebox.showerror("Ошибка экспорта", str(error))
            return
        messagebox.showinfo("Экспорт", f"Результат сохранён:\n{path}")

    def export_json(self) -> None:
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(
            title="Экспорт кластеров в JSON",
            defaultextension=".json",
            filetypes=(("JSON", "*.json"), ("Все файлы", "*.*")),
        )
        if not path:
            return
        try:
            export_result_json(self.result, path)
        except (OSError, TypeError, ValueError) as error:
            messagebox.showerror("Ошибка экспорта", str(error))
            return
        messagebox.showinfo("Экспорт", f"Результат сохранён:\n{path}")
