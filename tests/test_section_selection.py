"""Нормировка среднего концов в принадлежность ν и отбор по P ∈ [0,1]."""

import math

import pytest

from fuzzylib import ALPHAS, FuzzyNumber, chi2, crisp, select_by_section_mean


@pytest.mark.parametrize('mean', ['arithmetic', 'geometric'])
@pytest.mark.parametrize('comparison,indices', [('>', (2,)), ('>=', (1, 2)), ('<=', (0, 1)), ('<', (0,))])
def test_four_comparisons_include_equality_only_when_requested(mean, comparison, indices):
    result = select_by_section_mean([crisp(4), crisp(10), crisp(20)], .5, mean, comparison, .5)
    assert result.means == pytest.approx((4, 10, 20))
    assert result.values == pytest.approx((.2, .5, 1))
    assert result.indices == indices


@pytest.mark.parametrize('alpha', [.001, .37, .76, 1])
def test_means_are_calculated_from_true_endpoints_on_entered_level(alpha):
    numbers = [chi2(2), chi2(4), chi2(20)]
    arithmetic = select_by_section_mean(numbers, alpha, 'arithmetic', 'all', 'unused')
    geometric = select_by_section_mean(numbers, alpha, 'geometric', 'all')
    for number, a, g in zip(numbers, arithmetic.means, geometric.means):
        left, right = number.alpha_cut(alpha)
        assert a == pytest.approx((left+right)/2)
        assert g == pytest.approx(math.sqrt(left*right))
        assert left <= g <= a <= right
    assert arithmetic.indices == geometric.indices == (0, 1, 2)


def test_threshold_changes_only_selection_not_memberships_or_sections():
    numbers = [chi2(4), chi2(20)]
    low = select_by_section_mean(numbers, .5, threshold=0)
    high = select_by_section_mean(numbers, .5, threshold=1)
    assert low.indices == (0, 1)
    assert high.indices == ()
    assert low.values == high.values
    assert low.sections == high.sections


@pytest.mark.parametrize('threshold', ['text', math.nan, math.inf, None, -.1, 1.1])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError, match='P'):
        select_by_section_mean([chi2(4)], .5, threshold=threshold)


@pytest.mark.parametrize('alpha', [0, -.1, 1.1, math.nan])
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        select_by_section_mean([chi2(4)], alpha)


def test_geometric_mean_rejects_negative_endpoints_and_handles_zero():
    with pytest.raises(ValueError, match='неотрицательные'):
        select_by_section_mean([crisp(-4)], .5, 'geometric')
    assert select_by_section_mean([chi2(2)], .5, 'geometric').values == (0,)


def test_means_avoid_overflow_of_sum_and_product():
    number = FuzzyNumber([1e300]*len(ALPHAS), [4e300]*len(ALPHAS))
    assert select_by_section_mean([number], .5, 'geometric').means == pytest.approx((2e300,))
    assert select_by_section_mean([crisp(1e308)], .5).means == (1e308,)


def test_invalid_mean_or_comparison_rejected():
    with pytest.raises(ValueError, match='среднее'):
        select_by_section_mean([chi2(4)], .5, mean='unknown')
    with pytest.raises(ValueError, match='сравнение'):
        select_by_section_mean([chi2(4)], .5, comparison='=')


def test_normalization_uses_full_set_before_filter_and_is_recomputed_at_alpha():
    numbers = [chi2(2), chi2(4), chi2(20)]
    for mean in ('arithmetic', 'geometric'):
        for alpha in (.2, .76, 1):
            result = select_by_section_mean(numbers, alpha, mean, '<', .7)
            maximum = max(result.means)
            assert result.values == pytest.approx(tuple(s/maximum for s in result.means))
            assert all(0 <= value <= 1 for value in result.values)
            assert max(result.values) == 1
            assert result.indices == tuple(i for i, value in enumerate(result.values) if value < .7)
            assert 2 not in result.indices  # Максимум не перенормируется после отбора.


def test_all_zero_means_are_zero_membership_and_comparisons_keep_boundary():
    numbers = [crisp(0), crisp(0)]
    for mean in ('arithmetic', 'geometric'):
        strict = select_by_section_mean(numbers, .5, mean, '>', 0)
        weak = select_by_section_mean(numbers, .5, mean, '>=', 0)
        assert strict.values == weak.values == (0, 0)
        assert strict.indices == ()
        assert weak.indices == (0, 1)
    assert select_by_section_mean([], .5).values == ()


def test_point_clustering_uses_only_selected_plot_coordinates():
    import numpy as np
    from unittest.mock import patch
    from scipy.cluster.hierarchy import linkage
    from fuzzylib import cluster_section_points
    selection = select_by_section_mean([chi2(k) for k in (2, 4, 5, 20, 21)], .5, threshold=.1)
    before = (selection.values, selection.sections, selection.indices)
    with patch('fuzzylib.section_selection.linkage', wraps=linkage) as build_tree:
        labels = cluster_section_points(selection, 2)
    points = build_tree.call_args.args[0]
    assert np.allclose(points, [(selection.values[i], selection.sections[i].length) for i in selection.indices])
    assert set(labels) == {1, 2, 3, 4}  # Величина 0 не прошла P.
    assert labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[1] != labels[3]
    assert (selection.values, selection.sections, selection.indices) == before


@pytest.mark.parametrize('count', [0, 1, 4, True, 2.5, '2'])
def test_point_clustering_rejects_invalid_cluster_count(count):
    from fuzzylib import cluster_section_points
    selection = select_by_section_mean([crisp(4), crisp(10), crisp(20)], .5, comparison='all')
    with pytest.raises(ValueError, match='Количество кластеров'):
        cluster_section_points(selection, count)


@pytest.mark.parametrize('comparison,threshold', [('>', 1), ('<', .1)])
def test_point_clustering_requires_two_selected_points(comparison, threshold):
    from fuzzylib import cluster_section_points
    selection = select_by_section_mean([chi2(k) for k in (2, 4, 20)], .5, comparison=comparison, threshold=threshold)
    assert len(selection.indices) < 2
    with pytest.raises(ValueError, match='хотя бы 2'):
        cluster_section_points(selection, 2)


def test_point_clustering_supports_two_points_and_coincident_coordinates():
    from fuzzylib import cluster_section_points
    for numbers in ([crisp(4), crisp(10)], [crisp(10)]*3):
        selection = select_by_section_mean(numbers, .5, comparison='all')
        labels = cluster_section_points(selection, 2)
        assert set(labels) == set(range(len(numbers)))
        assert set(labels.values()) == {1, 2}
