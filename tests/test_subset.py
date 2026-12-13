"""Пользовательская ν на множестве нечётких величин и строгий срез по P."""

import json
import math

import pytest

from fuzzylib import (chi2, crisp, compile_membership_expression, export_fuzzy_subset_json,
                      select_fuzzy_subset, fuzzy_distance)


def test_strict_cut_calls_nu_once_and_preserves_input_order():
    numbers = [crisp(i) for i in range(4)]
    calls = []
    def nu(number):
        calls.append(number)
        return number.defuzzify() / 3
    result = select_fuzzy_subset(numbers, nu, 1 / 3)
    assert calls == numbers
    assert result.source == tuple(numbers)
    assert result.degrees == pytest.approx((0, 1/3, 2/3, 1))
    assert result.indices == (2, 3)
    assert result.members == (numbers[2], numbers[3])
    assert [n.defuzzify() for n in numbers] == pytest.approx(range(4))


def test_p_zero_one_and_empty_source():
    numbers = [crisp(0), crisp(1)]
    assert select_fuzzy_subset(numbers, lambda x: x.defuzzify(), 0).indices == (1,)
    assert select_fuzzy_subset(numbers, lambda x: x.defuzzify(), 1).indices == ()
    assert select_fuzzy_subset([], lambda x: .5, .2).members == ()


@pytest.mark.parametrize('P', [-.01, 1.01, 'nan', 'inf', None, 'text'])
def test_invalid_p(P):
    with pytest.raises(ValueError, match='P'):
        select_fuzzy_subset([crisp(1)], lambda x: .5, P)


@pytest.mark.parametrize('value', [-.01, 1.01, math.nan, math.inf, None, 'text', 1j])
def test_invalid_membership_degree_is_not_silently_normalized(value):
    with pytest.raises(ValueError, match='ν'):
        select_fuzzy_subset([crisp(1)], lambda x: value, .5)


def test_callable_can_use_whole_fuzzy_object_and_distance():
    reference = chi2(8)
    numbers = [chi2(8), chi2(40)]
    result = select_fuzzy_subset(numbers,
        lambda x: 1 / (1 + fuzzy_distance(x, reference, metric='alpha_l2')), .5)
    assert result.indices == (0,)
    assert result.degrees[0] == 1


@pytest.mark.parametrize('expression,centers,expected', [
    ('max(0, 1 - abs(c - 20)/10)', [0, 10, 15, 20, 25, 30], [0, 0, .5, 1, .5, 0]),
    ('exp(-((c-20)/5)**2)', [15, 20, 25], [math.exp(-1), 1, math.exp(-1)]),
    ('min(1, max(0, c/10))', [-2, 5, 12], [0, .5, 1]),
    ('sqrt(c)/10', [0, 25, 100], [0, .5, 1]),
    ('log(c)', [1, math.e], [0, 1]),
    ('+c - -0', [0, .5, 1], [0, .5, 1]),
])
def test_user_formula_evaluates_as_written(expression, centers, expected):
    result = select_fuzzy_subset([crisp(c) for c in centers], compile_membership_expression(expression), .5)
    assert result.degrees == pytest.approx(expected)


def test_k_and_center_are_distinct_and_k_is_not_invented_for_operations():
    x = chi2(8)
    assert compile_membership_expression('k/10')(x) == .8
    assert compile_membership_expression('c/10')(x) != .8
    with pytest.raises(ValueError, match='нет параметра k'):
        select_fuzzy_subset([x + x], compile_membership_expression('k/10'), .5)


@pytest.mark.parametrize('expression', [
    '', 'x', 'c +', 'open("file")', '__import__("os")', 'c.real', '[c]', '{c: 1}',
    '(lambda: 1)()', 'c[0]', 'c > 0', 'True', 'exp(c, 1)', 'max(c)', 'min()',
    'max(c, key=abs)', '1e999', '1+' * 150 + '1', '(' * 300 + 'c' + ')' * 300,
])
def test_invalid_or_non_arithmetic_expressions_are_rejected(expression):
    with pytest.raises(ValueError):
        compile_membership_expression(expression)


@pytest.mark.parametrize('expression', ['1/0', 'sqrt(-1)', 'exp(10000)', '(-1)**.5'])
def test_formula_domain_errors_identify_element(expression):
    with pytest.raises(ValueError, match='x_1'):
        select_fuzzy_subset([crisp(1)], compile_membership_expression(expression), .5)


def test_json_exports_actual_subset_and_membership_definition(tmp_path):
    source = [crisp(0), crisp(.5), crisp(1)]
    result = select_fuzzy_subset(source, compile_membership_expression('c'), .5)
    target = tmp_path / 'subset.json'
    export_fuzzy_subset_json(result, target, 'c')
    payload = json.loads(target.read_text())
    assert payload['definition'] == 'c'
    assert payload['comparison'] == '>'
    assert payload['P'] == .5
    assert payload['source_count'] == 3
    assert payload['selected_count'] == 1
    assert payload['members'][0]['index'] == 3
    assert payload['members'][0]['nu'] == 1
    assert payload['members'][0]['lefts'] == [1] * 21
    empty = select_fuzzy_subset(source, lambda x: 0, .5)
    export_fuzzy_subset_json(empty, target)
    assert json.loads(target.read_text())['members'] == []


@pytest.mark.parametrize('comparison,P,expected', [
    ('>', .5, (2,)), ('>=', .5, (1, 2)), ('<=', .5, (0, 1)), ('<', .5, (0,)),
    ('>', 0, (1, 2)), ('>=', 0, (0, 1, 2)), ('<=', 0, (0,)), ('<', 0, ()),
    ('>', 1, ()), ('>=', 1, (2,)), ('<=', 1, (0, 1, 2)), ('<', 1, (0, 1)),
])
def test_all_comparisons_and_boundary_equality(comparison, P, expected, tmp_path):
    source = [crisp(0), crisp(.5), crisp(1)]
    subset = select_fuzzy_subset(source, lambda x: x.defuzzify(), P, comparison=comparison)
    assert subset.indices == expected
    assert subset.comparison == comparison
    target = tmp_path / 'subset.json'
    export_fuzzy_subset_json(subset, target, 'c')
    payload = json.loads(target.read_text())
    assert payload['comparison'] == comparison
    assert [member['index'] for member in payload['members']] == [i + 1 for i in expected]
    assert select_fuzzy_subset([], lambda x: .5, P, comparison=comparison).indices == ()


@pytest.mark.parametrize('comparison', ['=', '!=', 'invalid', None])
def test_unknown_comparison_rejected(comparison):
    with pytest.raises(ValueError, match='Условие'):
        select_fuzzy_subset([], lambda x: .5, .5, comparison=comparison)
