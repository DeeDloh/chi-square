"""Просмотр заданных величин, концов α-срезов и отбора по их среднему."""

import tkinter as tk
from tkinter import ttk

from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app_gui.controls import NamedChoice
from app_gui.theme import configure_theme, resize_plot_fonts
from fuzzylib import ALPHAS, generate_chi2_numbers
from fuzzylib.section_selection import select_by_section_mean, cluster_section_points
from fuzzylib.sections import curve_above_alpha

MEANS = {"arithmetic": "Арифметическое: (a + b) / 2", "geometric": "Геометрическое: √(a·b)"}
COMPARISONS = {"all": "Без отбора", ">": "ν > P", ">=": "ν ≥ P", "<=": "ν ≤ P", "<": "ν < P"}
VIEWS = {"values": "Точки: ν и длина среза", "curves": "Кривые и α-срезы"}
SELECTED_COLOR = '#df6500'
REJECTED_COLOR = '#b0b0b0'


class SectionsTab(ttk.Frame):
    def __init__(self, parent, get_cluster_numbers=lambda: ()):
        super().__init__(parent, padding=8)
        configure_theme(self)
        self.get_cluster_numbers = get_cluster_numbers
        self.numbers, self.selection = [], None
        self.point_clusters, self.cluster_colors = {}, {}
        self.cluster_count_var = tk.StringVar(value="3")
        self.count_var = tk.StringVar(value="150")
        self.k_min = tk.StringVar(value="2")
        self.k_max = tk.StringVar(value="30")
        self.alpha_var = tk.StringVar(value="0.5")
        self.mean_var = tk.StringVar(value="arithmetic")
        self.comparison_var = tk.StringVar(value=">")
        self.threshold_var = tk.StringVar(value="0.5")
        self.view_var = tk.StringVar(value="values")
        self.status_var = tk.StringVar()
        source = ttk.LabelFrame(self, text="1. Сгенерировать набор нечётких величин χ²(k)", padding=6)
        source.pack(fill=tk.X)
        ttk.Label(source, text="Число (100–300)").pack(side=tk.LEFT)
        self.count_entry = ttk.Spinbox(source, textvariable=self.count_var, from_=100, to=300, width=6)
        self.count_entry.pack(side=tk.LEFT, padx=8)
        self.count_entry.bind("<Return>", self.generate_numbers)
        for label, variable in (("k от", self.k_min), ("до", self.k_max)):
            ttk.Label(source, text=label).pack(side=tk.LEFT)
            ttk.Entry(source, textvariable=variable, width=6).pack(side=tk.LEFT, padx=8)
        self.generate_button = ttk.Button(source, text="Сгенерировать", command=self.generate_numbers)
        self.generate_button.pack(side=tk.LEFT)
        ttk.Button(source, text="Из кластеризации", command=self.import_cluster_numbers).pack(side=tk.LEFT, padx=(8, 0))

        section = ttk.LabelFrame(self, text="2. Срез [a, b]; ν = среднее / max(средних) по всему набору", padding=6)
        section.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(section, text="Уровень α (0 < α ≤ 1)").pack(side=tk.LEFT)
        self.alpha_entry = ttk.Spinbox(section, textvariable=self.alpha_var, from_=.01, to=1,
                                      increment=.05, width=6, command=self.apply)
        self.alpha_entry.pack(side=tk.LEFT, padx=8)
        self.alpha_entry.bind("<Return>", self.apply)
        ttk.Label(section, text="Среднее концов").pack(side=tk.LEFT)
        choice = NamedChoice(section, self.mean_var, MEANS, width=30)
        choice.pack(side=tk.LEFT, padx=8)
        choice.bind("<<ComboboxSelected>>", self.apply)

        selection = ttk.LabelFrame(self, text="3. Отобрать величины по условию ν ⋄ P", padding=6)
        selection.pack(fill=tk.X, pady=(6, 0))
        choice = NamedChoice(selection, self.comparison_var, COMPARISONS, width=12)
        choice.pack(side=tk.LEFT)
        choice.bind("<<ComboboxSelected>>", self.apply)
        ttk.Label(selection, text="P — порог ν (0–1)").pack(side=tk.LEFT, padx=(12, 4))
        self.threshold_entry = ttk.Entry(selection, textvariable=self.threshold_var, width=8)
        self.threshold_entry.pack(side=tk.LEFT)
        self.threshold_entry.bind("<Return>", self.apply)
        self.apply_button = ttk.Button(selection, text="Применить", style="Accent.TButton", command=self.apply)
        self.apply_button.pack(side=tk.LEFT, padx=8)
        ttk.Label(self, textvariable=self.status_var, wraplength=900).pack(fill=tk.X, pady=6)
        self.figure = Figure(figsize=(8, 4), dpi=100, layout="constrained")
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        clustering = ttk.Frame(self)
        clustering.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        ttk.Label(clustering, text="Кластеров").pack(side=tk.LEFT)
        self.cluster_count_entry = ttk.Spinbox(clustering, textvariable=self.cluster_count_var, from_=2, to=300, width=5)
        self.cluster_count_entry.pack(side=tk.LEFT, padx=8)
        self.cluster_button = ttk.Button(clustering, text="Кластеризовать по P", command=self.run_point_clustering)
        self.cluster_button.pack(side=tk.LEFT)
        self.clear_cluster_button = ttk.Button(clustering, text="Сброс", command=self.clear_point_clustering)
        self.clear_cluster_button.pack(side=tk.LEFT, padx=8)
        choice = NamedChoice(clustering, self.view_var, VIEWS, width=23)
        choice.pack(side=tk.RIGHT)
        choice.bind("<<ComboboxSelected>>", self.draw)
        frame = ttk.Frame(self)
        frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.table = ttk.Treeview(frame, columns=("i", "k", "a", "b", "mean", "nu", "cluster", "selected"),
                                 show="headings", height=3, selectmode='browse')
        for column, title in zip(self.table['columns'], ("Величина", "k", "a — слева", "b — справа", "s — среднее", "ν (0–1)", "Кластер", "Отбор")):
            self.table.heading(column, text=title)
            self.table.column(column, width=120, anchor="center")
        self.table.tag_configure("rejected", foreground="#939ca9")
        self.table.tag_configure("selected", foreground=SELECTED_COLOR)
        self.table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(frame, command=self.table.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind("<<TreeviewSelect>>", self.draw)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.generate_numbers()

    def generate_numbers(self, _event=None):
        try:
            numbers = generate_chi2_numbers(count=int(self.count_var.get()),
                                            k_min=float(self.k_min.get()), k_max=float(self.k_max.get()),
                                            seed=42, spread="two_groups")
            self.apply(numbers=numbers)
        except (ValueError, OverflowError) as error:
            self.status_var.set(f"Ошибка набора: {error}")

    def import_cluster_numbers(self):
        numbers = list(self.get_cluster_numbers())
        if not numbers:
            self.status_var.set("Сначала создайте набор на вкладке «Кластеризация».")
            return
        self.apply(numbers=numbers)

    def apply(self, _event=None, *, numbers=None):
        self.threshold_entry.configure(state=tk.DISABLED if self.comparison_var.get() == 'all' else tk.NORMAL)
        try:
            result = select_by_section_mean(self.numbers if numbers is None else numbers,
                                           self.alpha_var.get(), self.mean_var.get(),
                                           self.comparison_var.get(), self.threshold_var.get())
        except (ValueError, TypeError, OverflowError) as error:
            self.status_var.set(f"Ошибка: {error}")
            return False
        self.numbers, self.selection = list(result.numbers), result
        self.point_clusters, self.cluster_colors = {}, {}
        selected = set(result.indices)
        self.table.delete(*self.table.get_children())
        for i, (number, section, mean, value) in enumerate(zip(result.numbers, result.sections, result.means, result.values)):
            self.table.insert('', tk.END, iid=str(i), values=(f"x_{i+1}", f"{number.k:.6g}",
                              f"{section.left:.6g}", f"{section.right:.6g}", f"{mean:.6g}", f"{value:.6g}",
                              '—', "Да" if i in selected else "Нет"), tags=('selected',) if i in selected else ('rejected',))
        self.update_status()
        self.draw()
        return True

    def update_status(self):
        result = self.selection
        symbol = {'>=': '≥', '<=': '≤'}.get(result.comparison, result.comparison)
        condition = "Без отбора" if result.comparison == 'all' else f"ν {symbol} {result.threshold:g}"
        text = f"α = {result.alpha:g}. {condition}. Выбрано {len(result.indices)} из {len(result.numbers)}; серым: {len(result.numbers)-len(result.indices)}."
        self.status_var.set(text + (f" Кластеров точек: {len(self.cluster_colors)}." if self.point_clusters else ""))

    def run_point_clustering(self):
        if not self.apply():  # Применяем введённые α и P до кластеризации.
            return
        try:
            labels = cluster_section_points(self.selection, int(self.cluster_count_var.get()))
        except (ValueError, TypeError, OverflowError) as error:
            self.status_var.set(f"Ошибка кластеризации: {error}")
            return
        self.point_clusters = labels
        count = len(set(labels.values()))
        # Тёмные оттенки читаются и в таблице на белом фоне.
        self.cluster_colors = {label: to_hex([c*.65 for c in colormaps['turbo']((label-1)/max(1, count-1))[:3]])
                               for label in sorted(set(labels.values()))}
        self.view_var.set('values')
        self.sync_cluster_table()
        self.update_status()
        self.draw()

    def clear_point_clustering(self):
        self.point_clusters, self.cluster_colors = {}, {}
        self.sync_cluster_table()
        self.update_status()
        self.draw()

    def sync_cluster_table(self):
        selected = set(self.selection.indices)
        for label, color in self.cluster_colors.items():
            self.table.tag_configure(f'cluster_{label}', foreground=color)
        for i in range(len(self.numbers)):
            label = self.point_clusters.get(i)
            self.table.set(str(i), 'cluster', label if label is not None else '—')
            self.table.item(str(i), tags=(f'cluster_{label}',) if label is not None
                            else ('selected',) if i in selected else ('rejected',))

    def draw(self, _event=None):
        result = self.selection
        if result is None:
            return
        self.axes.clear()
        selected = set(result.indices)
        focused = self.table.selection()
        if focused:
            i = int(focused[0])
            self.axes.set_title(f"x_{i+1}: k = {result.numbers[i].k:g}, ν = {result.values[i]:.6g}")
        for i, (number, section) in enumerate(zip(result.numbers, result.sections)):
            color = self.cluster_colors.get(self.point_clusters.get(i), SELECTED_COLOR) if i in selected else REJECTED_COLOR
            if self.view_var.get() == 'curves':
                xs, ys = curve_above_alpha(number, result.alpha)
                below = [j for j, alpha in enumerate(ALPHAS) if alpha < result.alpha]
                xs = [number.lefts[j] for j in below] + xs + [number.rights[j] for j in reversed(below)]
                ys = [ALPHAS[j] for j in below] + ys + [ALPHAS[j] for j in reversed(below)]
                line, = self.axes.plot(xs, ys, color=color, linewidth=1.5 if str(i) in focused else .8,
                                       alpha=.8 if i in selected else .5)
                line.set_gid(f"curve-{i}")
                self.axes.plot([section.left, section.right], [result.alpha]*2, color=color, linewidth=2)
                if str(i) in focused:
                    for endpoint, label in ((section.left, 'a'), (section.right, 'b')):
                        self.axes.annotate(f"{label}={endpoint:.4g}", (endpoint, result.alpha),
                                           xytext=(0, 12 if label == 'a' else -24), textcoords='offset points')
            else:
                artist = self.axes.scatter(result.values[i], section.length, color=color, s=30,
                                           zorder=3 if i in selected else 1,
                                           edgecolors='#403020' if i in selected else 'none', linewidths=.4)
                artist.set_gid(f"value-{i}")
        if self.view_var.get() == 'curves':
            self.axes.set(xlabel="x", ylabel="μ(x)", ylim=(-.03, 1.12))
            self.axes.axhline(result.alpha, color='gray', linestyle=':', label=f"α = {result.alpha:g}")
        else:
            self.axes.set(xlabel="ν — принадлежность (0–1)", ylabel="b−a", xlim=(-.03, 1.03))
            if result.comparison != 'all':
                self.axes.axvline(result.threshold, color='gray', linestyle=':', label=f"P = {result.threshold:g}")
        handles, labels = self.axes.get_legend_handles_labels()
        if self.point_clusters and len(self.cluster_colors) <= 8:
            for label, color in self.cluster_colors.items():
                handles.append(Line2D([], [], marker='o', linestyle='', color=color))
                labels.append(f'Кластер {label}')
        if handles:
            self.axes.legend(handles, labels, ncol=2, loc='upper left')
        self.axes.grid(alpha=.25)
        resize_plot_fonts(self, self.figure)
        self.canvas.draw()
