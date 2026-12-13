"""Срезы целых нечётких величин, отображение (m,l) и нормированная ширина."""

import json
import math

import pytest

from fuzzylib import (chi2, crisp, alpha_cut_features, curve_above_alpha,
                      compile_membership_expression, select_fuzzy_subset, export_fuzzy_subset_json)


@pytest.mark.parametrize('alpha', [.001, .0137, .37, .5, 1])
def test_section_geometry_and_curve_boundaries(alpha):
    numbers = [chi2(2), chi2(4), chi2(20)]
    features = alpha_cut_features(numbers, alpha)
    maximum = max(f.length for f in features)
    for number, f in zip(numbers, features):
        left, right = number.alpha_cut(alpha)
        assert (f.left, f.right) == (left, right)
        assert f.midpoint == pytest.approx((left+right)/2)
        assert f.length == pytest.approx(right-left)
        assert f.normalized_length == (f.length/maximum if maximum else 0)
        xs, ys = curve_above_alpha(number, alpha)
        assert xs[0] == left and xs[-1] == right
        assert ys[0] == ys[-1] == alpha
        assert all(y >= alpha for y in ys)
        assert len(xs) == len(ys)


@pytest.mark.parametrize('alpha', [0, -.01, 1.1, math.nan, math.inf, 'text'])
def test_graph_requires_finite_positive_alpha(alpha):
    with pytest.raises(ValueError):
        alpha_cut_features([chi2(4)], alpha)
    with pytest.raises(ValueError):
        curve_above_alpha(chi2(4), alpha)


def test_normalization_uses_full_A_not_selected_members(tmp_path):
    A = [chi2(4), chi2(20), chi2(40)]
    features = alpha_cut_features(A, .76)
    nu = compile_membership_expression('w', sections=dict(zip(A, features)))
    subset = select_fuzzy_subset(A, nu, .7, comparison='<')
    assert subset.degrees == tuple(f.normalized_length for f in features)
    assert subset.indices and 2 not in subset.indices
    target = tmp_path / 'subset.json'
    export_fuzzy_subset_json(subset, target, 'w', alpha=.76)
    payload = json.loads(target.read_text())
    assert payload['alpha'] == .76
    assert payload['max_section_length'] == features[2].length
    for member in payload['members']:
        f = features[member['index']-1]
        assert member['nu'] == member['section']['w'] == f.normalized_length
        assert member['section']['l'] == f.length


def test_user_function_can_depend_on_section_features():
    A = [chi2(4), chi2(20)]
    features = alpha_cut_features(A, .5)
    context = dict(zip(A, features))
    for expression, expected in [('m', [s.midpoint for s in features]),
                                 ('l', [s.length for s in features]),
                                 ('lmax', [max(s.length for s in features)] * 2),
                                 ('l/lmax', [s.normalized_length for s in features])]:
        nu = compile_membership_expression(expression, sections=context)
        assert [nu(x) for x in A] == pytest.approx(expected)
    with pytest.raises(ValueError, match='α-срезы'):
        select_fuzzy_subset(A, compile_membership_expression('w'), .5)


def test_core_has_zero_lengths_and_w_is_defined_as_zero():
    A = [chi2(4), chi2(20), crisp(10)]
    features = alpha_cut_features(A, 1)
    assert all(f.length == f.normalized_length == 0 for f in features)
    nu = compile_membership_expression('w', sections=dict(zip(A, features)))
    assert select_fuzzy_subset(A, nu, 0).members == ()
    assert select_fuzzy_subset(A, nu, 0, comparison='>=').members == tuple(A)
    assert alpha_cut_features([], .5) == ()


def test_alpha_changes_values_used_by_nu():
    A = [chi2(2), chi2(4), chi2(20)]
    widths = [alpha_cut_features(A, alpha) for alpha in (.2, .8)]
    assert any(a.normalized_length != b.normalized_length for a,b in zip(*widths))


@pytest.mark.parametrize('alpha', [.0137, .37, .76])
def test_chi2_four_sections_against_independent_lambert_w_solution(alpha):
    from scipy.special import lambertw
    # μ₄(x) = (x/2) exp(1−x/2); the two real branches give the endpoints.
    expected = [-2 * lambertw(-alpha/math.e, branch).real for branch in (0, -1)]
    section, = alpha_cut_features([chi2(4)], alpha)
    assert (section.left, section.right) == pytest.approx(expected, abs=1e-9)
