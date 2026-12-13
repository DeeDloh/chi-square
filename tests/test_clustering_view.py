"""Кластеризация отделена от просмотра срезов и отбора по среднему."""

import json
import tkinter as tk
from tkinter import font, ttk
from unittest.mock import patch

import pytest

from app_gui.main import add_font_menu
from app_gui.tab_clustering import ClusteringTab
from app_gui.tab_operations import OperationsTab
from app_gui.tab_sections import SectionsTab


@pytest.fixture
def gui():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('Нет доступного дисплея для Tkinter')
    root.geometry('950x650')
    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True)
    operations = OperationsTab(notebook)
    clustering = ClusteringTab(notebook)
    sections = SectionsTab(notebook, lambda: clustering.numbers)
    for tab, name in zip((operations, clustering, sections), ('Операции', 'Кластеризация', 'Величины и срезы')):
        notebook.add(tab, text=name)
    root.update()
    yield root, notebook, operations, clustering, sections
    root.destroy()


def test_clustering_contains_only_cluster_settings_and_full_dataset(gui, tmp_path):
    _, notebook, _, tab, _ = gui
    notebook.select(tab)
    tab.count_var.set('100')
    tab.run_clustering()
    assert len(tab.numbers) == len(tab.member_table.get_children()) == 100
    assert tab.result.n_clusters == 4
    assert not hasattr(tab, 'alpha_var')
    assert not hasattr(tab, 'threshold_var')
    assert not hasattr(tab, 'nu_expression_var')
    for cluster in tab.result.clusters:
        for i in cluster.indices:
            row = tab.member_table.item(str(i))['values']
            assert int(row[3]) == cluster.cluster_id
            assert (row[4] == 'Да') == (i == cluster.medoid_index)
    target = tmp_path / 'clusters.json'
    with patch('tkinter.filedialog.asksaveasfilename', return_value=str(target)):
        from fuzzylib.clustering import export_result_json
        tab.export('json', export_result_json)
    assert sum(c['size'] for c in json.loads(target.read_text())['clusters']) == 100
    tab.view_var.set('points')
    tab.draw()
    assert sum(len(a.get_offsets()) for a in tab.axes.collections) == 100


@pytest.mark.parametrize('mode,value', [('threshold', '2.5'), ('auto', None)])
def test_other_clustering_modes_still_work(gui, mode, value):
    _, _, _, tab, _ = gui
    tab.count_var.set('100')
    tab.criterion_var.set(mode)
    tab._on_criterion_changed()
    if value:
        tab.parameter_var.set(value)
    tab.run_clustering()
    assert tab.result is not None
    assert len(tab.result.labels) == 100


def test_invalid_clustering_input_keeps_result_and_remembers_mode_parameters(gui):
    _, _, _, tab, _ = gui
    tab.count_var.set('100')
    tab.run_clustering()
    previous = tab.result
    tab.count_var.set('text')
    tab.run_clustering()
    assert tab.result is previous
    assert 'Ошибка' in tab.status_var.get()
    tab.parameter_var.set('7')
    tab.criterion_var.set('auto')
    tab._on_criterion_changed()
    assert not tab.parameter_frame.winfo_manager()
    tab.criterion_var.set('fixed')
    tab._on_criterion_changed()
    assert tab.parameter_var.get() == '7'


def test_sections_generate_150_functions_and_compute_each_cut_and_mean(gui):
    _, _, _, _, tab = gui
    result = tab.selection
    assert len(tab.numbers) == len(tab.table.get_children()) == 150
    assert all(2 <= n.k <= 30 for n in tab.numbers)
    for i, (number, mean, value) in enumerate(zip(tab.numbers, result.means, result.values)):
        a, b = number.alpha_cut(.5)
        assert mean == pytest.approx((a+b)/2)
        assert value == pytest.approx(mean/max(result.means))
        row = tab.table.item(str(i))['values']
        assert float(row[2]) == pytest.approx(a, rel=1e-5)
        assert float(row[3]) == pytest.approx(b, rel=1e-5)
        assert float(row[4]) == pytest.approx(mean, rel=1e-5)
        assert float(row[5]) == pytest.approx(value, rel=1e-5)
    assert all(0 <= value <= 1 for value in result.values)
    assert max(result.values) == 1
    assert tab.view_var.get() == "values"
    assert len(tab.axes.collections) == 150


@pytest.mark.parametrize('comparison', ['>', '>=', '<=', '<'])
def test_geometric_mean_filter_keeps_rejected_points_gray(gui, comparison):
    _, _, _, _, tab = gui
    tab.mean_var.set('geometric')
    tab.comparison_var.set(comparison)
    tab.threshold_var.set('.5')
    tab.view_var.set('values')
    tab.apply()
    result = tab.selection
    assert result.threshold == .5
    assert len(tab.axes.collections) == 150
    for i, (value, section, artist) in enumerate(zip(result.values, result.sections, tab.axes.collections)):
        assert value == pytest.approx((section.left*section.right)**.5 / max(result.means))
        assert tuple(artist.get_offsets()[0]) == pytest.approx((value, section.length))
        passed = i in result.indices
        assert tab.table.item(str(i))['values'][-1] == ('Да' if passed else 'Нет')
        assert ('rejected' in tab.table.item(str(i))['tags']) == (not passed)
        if not passed:
            assert artist.get_facecolors()[0, :3] == pytest.approx([176/255]*3)
    assert tab.axes.get_xlabel() == 'ν — принадлежность (0–1)'
    assert tab.axes.get_ylabel() == 'b−a'
    assert tab.axes.get_xlim()[0] <= 0 and tab.axes.get_xlim()[1] >= 1
    assert any(list(line.get_xdata()) == [.5, .5] for line in tab.axes.lines)


def test_all_rejected_curves_remain_visible_and_alpha_not_P_sets_cut(gui):
    _, _, _, _, tab = gui
    tab.comparison_var.set('>')
    tab.threshold_var.set('1')
    tab.alpha_var.set('.76')
    tab.view_var.set('curves')
    tab.apply()
    assert tab.selection.indices == ()
    curves = [line for line in tab.axes.lines if line.get_gid()]
    assert len(curves) == 150
    assert all(line.get_color() == '#b0b0b0' for line in curves)
    tab.table.selection_set('0')
    tab.draw()
    assert len(tab.axes.texts) == 2
    assert any(t.get_text().startswith('a=') for t in tab.axes.texts)
    assert any(t.get_text().startswith('b=') for t in tab.axes.texts)
    assert any(list(line.get_ydata()) == [.76, .76] for line in tab.axes.lines)
    previous_sections = tab.selection.sections
    tab.threshold_var.set('0')
    tab.apply()
    assert len(tab.selection.indices) == 150
    assert tab.selection.sections == previous_sections
    tab.alpha_var.set('.2')
    tab.apply()
    assert tab.selection.sections != previous_sections


def test_sections_failures_do_not_replace_applied_dataset_or_graph(gui):
    _, _, _, _, tab = gui
    previous = tab.selection
    for value in ('', '1', 'nan', 'text'):
        tab.count_var.set(value)
        tab.generate_numbers()
        assert 'Ошибка' in tab.status_var.get()
        assert tab.selection is previous
    tab.alpha_var.set('0')
    tab.apply()
    assert tab.selection is previous
    tab.alpha_var.set('.5')
    tab.comparison_var.set('>')
    tab.threshold_var.set('nan')
    tab.apply()
    assert tab.selection is previous


def test_import_from_clustering_is_optional_and_does_not_change_clusters(gui):
    _, _, _, clustering, tab = gui
    previous = tab.selection
    tab.import_cluster_numbers()
    assert tab.selection is previous
    assert 'Сначала' in tab.status_var.get()
    clustering.count_var.set('100')
    clustering.run_clustering()
    result = clustering.result
    labels = result.labels.copy()
    tab.import_cluster_numbers()
    assert len(tab.numbers) == 100
    assert all(a is b for a, b in zip(tab.numbers, clustering.numbers))
    tab.comparison_var.set('>')
    tab.threshold_var.set('.7')
    tab.apply()
    assert clustering.result is result
    assert (result.labels == labels).all()
    assert sum(c.size for c in result.clusters) == 100


@pytest.mark.parametrize('index', [1, 2])
def test_split_tabs_fit_minimum_window(gui, index):
    root, notebook, _, clustering, sections = gui
    tab = (None, clustering, sections)[index]
    notebook.select(tab)
    root.update()
    widgets = (tab.generate_button,) if index == 1 else (tab.count_entry, tab.generate_button, tab.alpha_entry,
              tab.threshold_entry, tab.apply_button, tab.cluster_count_entry, tab.cluster_button, tab.clear_cluster_button)
    for widget in widgets:
        assert widget.winfo_ismapped()
        assert widget.winfo_height() >= widget.winfo_reqheight()
        assert widget.winfo_rootx() >= root.winfo_rootx()
        assert widget.winfo_rootx()+widget.winfo_width() <= root.winfo_rootx()+root.winfo_width()
        assert widget.winfo_rooty()+widget.winfo_height() <= root.winfo_rooty()+root.winfo_height()
    assert tab.canvas.get_tk_widget().winfo_height() >= 120


def test_font_setting_updates_all_three_tabs_and_survives_redraw(gui):
    root, _, operations, clustering, sections = gui
    add_font_menu(root, (operations, clustering, sections))
    before = font.nametofont('TkDefaultFont', root=root).metrics('linespace')
    menu = root.nametowidget(root['menu'])
    view = root.nametowidget(menu.entrycget(0, 'menu'))
    with patch('app_gui.main.simpledialog.askinteger', return_value=16):
        view.invoke(0)
    assert font.nametofont('TkDefaultFont', root=root).metrics('linespace') > before
    sections.apply()
    operations.calculate()
    assert sections.axes.xaxis.label.get_fontsize() == 16
    assert operations.figure.axes[0].xaxis.label.get_fontsize() == 16
    with patch('app_gui.main.simpledialog.askinteger', return_value=None):
        view.invoke(0)
    assert root.font_size == 16


def test_sections_regenerate_count_and_range_then_reuse_same_functions(gui):
    _, _, _, _, tab = gui
    tab.count_var.set('100')
    tab.k_min.set('6')
    tab.k_max.set('8')
    tab.generate_numbers()
    assert len(tab.numbers) == len(tab.selection.sections) == 100
    assert all(6 <= n.k <= 8 for n in tab.numbers)
    numbers = tuple(tab.numbers)
    with patch('app_gui.tab_sections.generate_chi2_numbers', side_effect=AssertionError('Набор не должен меняться')):
        tab.alpha_var.set('.76')
        tab.mean_var.set('geometric')
        tab.comparison_var.set('>')
        tab.threshold_var.set('.5')
        tab.apply()
        assert tab.selection.alpha == .76
        assert len(tab.selection.values) == 100
        assert all(a is b for a, b in zip(numbers, tab.numbers))
        sections = tab.selection.sections
        values = tab.selection.values
        points = [tuple(artist.get_offsets()[0]) for artist in tab.axes.collections]
        tab.threshold_var.set('1')
        tab.apply()
        assert not tab.selection.indices
        assert tab.selection.sections == sections
        assert tab.selection.values == values
        assert [tuple(artist.get_offsets()[0]) for artist in tab.axes.collections] == points
        assert len(tab.table.get_children()) == 100


def test_default_points_use_orange_and_keep_rejected_gray(gui):
    from matplotlib.colors import to_rgb
    from app_gui.tab_sections import SELECTED_COLOR, REJECTED_COLOR
    _, _, _, _, tab = gui
    selected = set(tab.selection.indices)
    for i, artist in enumerate(tab.axes.collections):
        expected = SELECTED_COLOR if i in selected else REJECTED_COLOR
        assert artist.get_facecolors()[0, :3] == pytest.approx(to_rgb(expected))
    assert not tab.point_clusters


def test_point_clustering_applies_current_P_and_matches_table_colors(gui):
    from matplotlib.colors import to_rgb
    _, _, _, clustering, tab = gui
    initial_values, initial_sections = tab.selection.values, tab.selection.sections
    coordinates = [tuple(a.get_offsets()[0]) for a in tab.axes.collections]
    tab.threshold_var.set('.7')  # Кнопка кластеризации сама применяет новое условие.
    tab.cluster_count_var.set('3')
    tab.run_point_clustering()
    assert tab.selection.threshold == .7
    assert set(tab.point_clusters) == set(tab.selection.indices)
    assert set(tab.point_clusters.values()) == {1, 2, 3}
    assert tab.selection.values == initial_values
    assert tab.selection.sections == initial_sections
    assert [tuple(a.get_offsets()[0]) for a in tab.axes.collections] == coordinates
    for i, artist in enumerate(tab.axes.collections):
        label = tab.point_clusters.get(i)
        assert str(tab.table.set(str(i), 'cluster')) == (str(label) if label else '—')
        if label:
            assert artist.get_facecolors()[0, :3] == pytest.approx(to_rgb(tab.cluster_colors[label]))
        else:
            assert artist.get_facecolors()[0, :3] == pytest.approx([176/255]*3)
    assert 'Кластеров точек: 3' in tab.status_var.get()
    assert any(text.get_text() == 'Кластер 1' for text in tab.axes.get_legend().get_texts())
    assert clustering.result is None  # Вторая вкладка не запускается и не изменяется.
    tab.clear_point_clustering()
    assert not tab.point_clusters
    assert tab.selection.values == initial_values
    assert all(tab.table.set(str(i), 'cluster') == '—' for i in range(150))
    from app_gui.tab_sections import SELECTED_COLOR
    for i in tab.selection.indices:
        assert tab.axes.collections[i].get_facecolors()[0, :3] == pytest.approx(to_rgb(SELECTED_COLOR))


@pytest.mark.parametrize('field,value', [('threshold_var', '.8'), ('alpha_var', '.76'), ('mean_var', 'geometric')])
def test_changing_selection_resets_point_clustering(gui, field, value):
    _, _, _, _, tab = gui
    tab.run_point_clustering()
    assert tab.point_clusters
    getattr(tab, field).set(value)
    tab.apply()
    assert not tab.point_clusters
    assert not tab.cluster_colors
    assert all(tab.table.set(str(i), 'cluster') == '—' for i in range(150))


def test_point_clustering_errors_preserve_last_valid_plot_and_do_not_label_rejected(gui):
    _, _, _, _, tab = gui
    tab.run_point_clustering()
    labels = tab.point_clusters.copy()
    tab.threshold_var.set('bad input')
    tab.run_point_clustering()
    assert tab.point_clusters == labels
    assert 'Ошибка' in tab.status_var.get()
    tab.threshold_var.set('1')
    tab.run_point_clustering()
    assert 'хотя бы 2' in tab.status_var.get()
    assert not tab.point_clusters
    assert len(tab.axes.collections) == 150
    tab.threshold_var.set('.5')
    tab.cluster_count_var.set('300')
    tab.run_point_clustering()
    assert 'Количество кластеров' in tab.status_var.get()
    assert not tab.point_clusters
