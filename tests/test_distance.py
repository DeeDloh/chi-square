import numpy as np
import pytest

from fuzzylib.core import chi2
from fuzzylib.distance import (
    alpha_cut_distance,
    fuzzy_distance,
    pairwise_distance_matrix,
)


@pytest.fixture

def numbers():
    return [chi2(3, "A"), chi2(8, "B"), chi2(15, "C")]


def test_distance_from_number_to_itself_is_zero(numbers):
    for metric in ("l1", "l2", "alpha_l1", "alpha_l2", "hamming"):
        assert fuzzy_distance(numbers[0], numbers[0], metric=metric) == pytest.approx(0.0)


def test_distance_is_symmetric_and_nonnegative(numbers):
    for metric in ("l1", "l2", "alpha_l1", "alpha_l2", "hamming"):
        forward = fuzzy_distance(numbers[0], numbers[1], metric=metric)
        backward = fuzzy_distance(numbers[1], numbers[0], metric=metric)
        assert forward >= 0
        assert forward == pytest.approx(backward)


def test_alpha_cut_distance_supports_both_norms(numbers):
    assert alpha_cut_distance(numbers[0], numbers[1], "l1") > 0
    assert alpha_cut_distance(numbers[0], numbers[1], "l2") > 0
    with pytest.raises(ValueError):
        alpha_cut_distance(numbers[0], numbers[1], "bad")


def test_distance_matrix_properties(numbers):
    matrix = pairwise_distance_matrix(numbers, metric="alpha_l2")
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 0)
    assert np.all(matrix >= 0)


def test_profile_metrics_return_finite_values(numbers):
    for metric in ("l1", "l2", "hamming"):
        value = fuzzy_distance(numbers[0], numbers[1], metric=metric, grid_size=128)
        assert np.isfinite(value)
        assert value > 0


def test_invalid_metric_and_empty_matrix_are_rejected(numbers):
    with pytest.raises(ValueError):
        fuzzy_distance(numbers[0], numbers[1], metric="unknown")
    with pytest.raises(ValueError):
        pairwise_distance_matrix([], metric="l2")


def test_hamming_grows_with_difference():
    base = chi2(5)
    near = fuzzy_distance(base, chi2(5.5), metric="hamming")
    far = fuzzy_distance(base, chi2(60), metric="hamming")
    assert 0 < near < far <= 1
