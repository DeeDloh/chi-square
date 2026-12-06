"""Отбор для графика не изменяет математический результат кластеризации."""

import math
import tkinter as tk
from unittest.mock import patch

import numpy as np
import pytest

from app_gui.tab_clustering import ClusteringTab, visible_members
from fuzzylib import chi2, crisp
from fuzzylib.clustering import Cluster, cluster_numbers


@pytest.fixture
def cluster():
    a, b = chi2(4, 'A'), chi2(8, 'B')
    return Cluster(1, (0, 1), (a, b), 0, a)


def test_all_ignores_unused_threshold(cluster):
    assert visible_members(cluster, 'all', 'not a number') is cluster.members


@pytest.mark.parametrize('mode,threshold,expected', [
    ('k_gt', 4, ['B']), ('k_lt', 8, ['A']),
    ('k_gt', 8, []), ('k_lt', 4, []),
    ('size_gt', 1, ['A', 'B']), ('size_lt', 3, ['A', 'B']),
    ('size_gt', 2, []), ('size_lt', 2, []),
])
def test_strict_filter_and_cluster_size(cluster, mode, threshold, expected):
    selected = visible_members(cluster, mode, threshold)
    assert [member.name for member in selected] == expected
    assert cluster.size == 2
    assert cluster.indices == (0, 1)


def test_center_filter_uses_defuzzification_not_k(cluster):
    a, b = cluster.members
    assert visible_members(cluster, 'center_gt', a.defuzzify()) == (b,)
    assert visible_members(cluster, 'center_lt', b.defuzzify()) == (a,)
    assert visible_members(cluster, 'center_gt', b.defuzzify()) == ()
    # k_A = 4, но центр A меньше 3.
    assert visible_members(cluster, 'k_gt', 3) == (a, b)
    assert visible_members(cluster, 'center_gt', 3) == (b,)


@pytest.mark.parametrize('threshold', [None, '', 'text', 'nan', 'inf', -math.inf])
def test_invalid_threshold_rejected(cluster, threshold):
    with pytest.raises(ValueError, match='N'):
        visible_members(cluster, 'k_gt', threshold)


def test_unknown_filter_rejected(cluster):
    with pytest.raises(ValueError, match='фильтр'):
        visible_members(cluster, 'unknown', 5)


def test_k_filter_does_not_invent_k_for_general_fuzzy_numbers():
    number = crisp(5)
    cluster = Cluster(1, (0,), (number,), 0, number)
    assert visible_members(cluster, 'k_gt', 0) == ()
    assert visible_members(cluster, 'center_gt', 0) == (number,)


@pytest.fixture
def gui():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('Нет доступного дисплея для Tkinter')
    root.withdraw()
    root.geometry('950x650')
    tab = ClusteringTab(root)
    tab.pack(fill=tk.BOTH, expand=True)
    numbers = [chi2(k) for k in (3, 4, 5, 10, 11, 12)]
    result = cluster_numbers(numbers, method='hierarchical', n_clusters=2, metric='alpha_l2')
    tab.numbers, tab.result = numbers, result
    yield root, tab
    root.destroy()


def point_count(tab):
    return sum(len(points.get_offsets()) for points in tab.axes.collections)


def test_plot_filter_updates_points_and_restores_all(gui, tmp_path):
    _, tab = gui
    result = tab.result
    labels = result.labels.copy()
    tab._draw_clusters(result)
    initial_colors = {artist.get_label(): artist.get_facecolors().copy()
                      for artist in tab.axes.collections}
    tab.plot_filter_var.set('k_gt')
    tab.plot_threshold_var.set('10')
    tab.apply_plot_filter()
    assert point_count(tab) == 2
    assert '2 из 6' in tab.plot_status_var.get()
    for artist in tab.axes.collections:
        assert np.array_equal(artist.get_facecolors(), initial_colors[artist.get_label()])
    assert tab.result is result
    assert np.array_equal(result.labels, labels)
    assert [cluster.size for cluster in result.clusters] == [3, 3]
    path = tmp_path / 'filtered-view.json'
    with patch('tkinter.filedialog.asksaveasfilename', return_value=str(path)):
        tab.export_json()
    import json
    payload = json.loads(path.read_text())
    assert sum(cluster['size'] for cluster in payload['clusters']) == 6
    tab.plot_filter_var.set('all')
    tab.plot_threshold_var.set('bad input')
    tab._on_plot_filter_changed()
    assert point_count(tab) == 6
    assert str(tab.plot_threshold_entry['state']) == 'disabled'


def test_empty_plot_and_invalid_threshold(gui):
    _, tab = gui
    tab.plot_filter_var.set('k_lt')
    tab.plot_threshold_var.set('0')
    tab._on_plot_filter_changed()
    assert point_count(tab) == 0
    assert any('Нет величин' in text.get_text() for text in tab.axes.texts)
    assert '0 из 6' in tab.plot_status_var.get()
    tab.plot_threshold_var.set('nan')
    tab.apply_plot_filter()
    assert 'Ошибка фильтра' in tab.plot_status_var.get()
    assert point_count(tab) == 0
    tab.plot_filter_var.set('size_gt')
    tab.plot_threshold_var.set('3')
    tab.apply_plot_filter()
    assert point_count(tab) == 0  # Строгое сравнение, равенство не включается.
    tab.plot_threshold_var.set('2')
    tab.apply_plot_filter()
    assert point_count(tab) == 6


def test_filter_controls_and_exports_fit_minimum_window(gui):
    root, tab = gui
    root.deiconify()
    root.update()
    for widget in (tab.plot_filter_choice, tab.plot_threshold_entry,
                   tab.plot_apply_button, tab.export_csv_button, tab.export_json_button):
        assert widget.winfo_ismapped()
        assert widget.winfo_rootx() >= root.winfo_rootx()
        assert widget.winfo_rootx() + widget.winfo_width() <= root.winfo_rootx() + root.winfo_width()
        assert widget.winfo_rooty() + widget.winfo_height() <= root.winfo_rooty() + root.winfo_height()
    assert tab.canvas.get_tk_widget().winfo_height() >= 150


def test_new_result_replaces_old_plot_even_with_invalid_filter(gui):
    _, tab = gui
    previous_result = tab.result
    tab._draw_clusters(previous_result)
    tab.count_var.set('100')
    tab.plot_filter_var.set('k_gt')
    tab.plot_threshold_var.set('invalid')
    tab.run_clustering()
    assert tab.result is not previous_result
    assert len(tab.result.labels) == 100
    assert point_count(tab) == 100
    assert 'Ошибка фильтра' in tab.plot_status_var.get()
