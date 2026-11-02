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
from fuzzylib.generator import SPREAD_MODES, generate_chi2_numbers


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
        generation = ttk.LabelFrame(self, text="1. Генерация набора", padding=8)
        generation.pack(fill=tk.X, pady=(0, 8))

        fields = (
            ("Количество (100–300):", self.count_var, 8),
            ("k min:", self.k_min_var, 8),
            ("k max:", self.k_max_var, 8),
            ("Seed:", self.seed_var, 8),
        )
        for column, (label, variable, width) in enumerate(fields):
            ttk.Label(generation, text=label).grid(row=0, column=column * 2, sticky="w", padx=(0, 4))
            ttk.Entry(generation, textvariable=variable, width=width).grid(
                row=0, column=column * 2 + 1, sticky="w", padx=(0, 10)
            )

        ttk.Label(generation, text="Режим разброса:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Combobox(
            generation,
            textvariable=self.spread_var,
            values=SPREAD_MODES,
            state="readonly",
            width=14,
        ).grid(row=1, column=1, sticky="w", pady=(8, 0))
        ttk.Button(generation, text="Сгенерировать", command=self.generate).grid(
            row=1, column=2, columnspan=2, sticky="w", padx=(8, 0), pady=(8, 0)
        )
        generation.columnconfigure(7, weight=1)

        clustering = ttk.LabelFrame(self, text="2. Параметры кластеризации", padding=8)
        clustering.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(clustering, text="Метод:").grid(row=0, column=0, sticky="w")
        self.method_combo = ttk.Combobox(
            clustering,
            textvariable=self.method_var,
            values=("kmedoids", "hierarchical"),
            state="readonly",
            width=15,
        )
        self.method_combo.grid(row=0, column=1, sticky="w", padx=(4, 12))
        self.method_combo.bind("<<ComboboxSelected>>", self._on_method_changed)

        ttk.Label(clustering, text="Метрика:").grid(row=0, column=2, sticky="w")
        ttk.Combobox(
            clustering,
            textvariable=self.metric_var,
            values=("l1", "l2", "alpha_l1", "alpha_l2", "hamming"),
            state="readonly",
            width=12,
        ).grid(row=0, column=3, sticky="w", padx=(4, 12))

        ttk.Label(clustering, text="Критерий:").grid(row=0, column=4, sticky="w")
        criterion_combo = ttk.Combobox(
            clustering,
            textvariable=self.criterion_var,
            values=("fixed", "auto", "threshold"),
            state="readonly",
            width=13,
        )
        criterion_combo.grid(row=0, column=5, sticky="w", padx=(4, 0))
        criterion_combo.bind("<<ComboboxSelected>>", self._on_criterion_changed)

        ttk.Label(clustering, text="Число кластеров:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.clusters_entry = ttk.Entry(clustering, textvariable=self.clusters_var, width=8)
        self.clusters_entry.grid(row=1, column=1, sticky="w", padx=(4, 12), pady=(8, 0))

        ttk.Label(clustering, text="Максимум k (авто):").grid(row=1, column=2, sticky="w", pady=(8, 0))
        self.max_clusters_entry = ttk.Entry(clustering, textvariable=self.max_clusters_var, width=8)
        self.max_clusters_entry.grid(row=1, column=3, sticky="w", padx=(4, 12), pady=(8, 0))

        ttk.Label(clustering, text="Порог расстояния:").grid(row=1, column=4, sticky="w", pady=(8, 0))
        self.threshold_entry = ttk.Entry(clustering, textvariable=self.threshold_var, width=8)
        self.threshold_entry.grid(row=1, column=5, sticky="w", padx=(4, 0), pady=(8, 0))

        ttk.Label(clustering, text="Связь:").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.linkage_combo = ttk.Combobox(
            clustering,
            textvariable=self.linkage_var,
            values=("single", "complete", "average", "weighted"),
            state="readonly",
            width=15,
        )
        self.linkage_combo.grid(row=2, column=1, sticky="w", padx=(4, 12), pady=(8, 0))

        ttk.Button(clustering, text="Выполнить кластеризацию", command=self.run_clustering).grid(
            row=2, column=2, columnspan=2, sticky="w", padx=(0, 8), pady=(8, 0)
        )
        self.export_csv_button = ttk.Button(
            clustering, text="Экспорт CSV", command=self.export_csv, state=tk.DISABLED
        )
        self.export_csv_button.grid(row=2, column=4, sticky="w", pady=(8, 0))
        self.export_json_button = ttk.Button(
            clustering, text="Экспорт JSON", command=self.export_json, state=tk.DISABLED
        )
        self.export_json_button.grid(row=2, column=5, sticky="w", pady=(8, 0))

        ttk.Label(self, textvariable=self.status_var, anchor="w").pack(fill=tk.X, pady=(0, 6))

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
        self.axes.set_ylabel("Дефаззифицированное значение")
        self.axes.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.figure, master=graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.output = tk.Text(output_frame, height=9, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(output_frame, orient=tk.VERTICAL, command=self.output.yview)
        self.output.configure(yscrollcommand=scrollbar.set)
        self.output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.output.insert(tk.END, "Результаты кластеризации будут показаны здесь.\n")

    def _on_criterion_changed(self, _event=None) -> None:
        self._update_criterion_controls()

    def _on_method_changed(self, _event=None) -> None:
        if self.criterion_var.get() != "threshold":
            self.linkage_combo.configure(
                state="readonly" if self.method_var.get() == "hierarchical" else tk.DISABLED
            )

    def _update_criterion_controls(self) -> None:
        criterion = self.criterion_var.get()
        self.clusters_entry.configure(state=tk.NORMAL if criterion == "fixed" else tk.DISABLED)
        self.max_clusters_entry.configure(state=tk.NORMAL if criterion == "auto" else tk.DISABLED)
        self.threshold_entry.configure(state=tk.NORMAL if criterion == "threshold" else tk.DISABLED)

        if criterion == "threshold":
            self.method_var.set("hierarchical")
            self.method_combo.configure(state=tk.DISABLED)
            self.linkage_combo.configure(state="readonly")
        else:
            self.method_combo.configure(state="readonly")
            self.linkage_combo.configure(
                state="readonly" if self.method_var.get() == "hierarchical" else tk.DISABLED
            )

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
        self.result = None
        self.export_csv_button.configure(state=tk.DISABLED)
        self.export_json_button.configure(state=tk.DISABLED)
        self.status_var.set(
            f"Сгенерировано объектов: {len(numbers)}; режим: {self.spread_var.get()}; seed: {seed}."
        )
        self.axes.clear()
        self.axes.set_title("Сгенерированный набор")
        self.axes.set_xlabel("Параметр k")
        self.axes.set_ylabel("Дефаззифицированное значение")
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
            f"Режим разброса: {self.spread_var.get()}\n"
            f"Seed: {seed}\n"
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

        self.axes.set_title(f"Результат кластеризации: {result.method}, метрика {result.metric}")
        self.axes.set_xlabel("Параметр k")
        self.axes.set_ylabel("Дефаззифицированное значение")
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
            f"Метод: {result.method}",
            f"Метрика: {result.metric}",
            f"Количество кластеров: {result.n_clusters}",
            f"Расстояния между объектами: медиана {np.median(upper):.4f}, "
            f"максимум {np.max(upper):.4f} (ориентир для порога)",
            f"Коэффициент силуэта: {silhouette}",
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
                f"медоид = {cluster.medoid.name}; "
                + (f"k = {cluster.medoid.k:.3f}; " if cluster.medoid.k is not None else "")
                + f"центр = {cluster.medoid.defuzzify():.3f}"
            )
        self._write_output("\n".join(lines) + "\n")

    def _write_output(self, text: str) -> None:
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)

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
