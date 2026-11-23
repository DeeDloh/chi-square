import pytest

from fuzzylib.generator import generate_chi2_numbers


@pytest.mark.parametrize("count", [100, 200, 300])
def test_generator_returns_100_to_300_fuzzy_numbers(count):
    numbers = generate_chi2_numbers(count=count, k_min=2, k_max=20, seed=7)
    assert len(numbers) == count
    assert all(number.k is not None and 2 <= number.k <= 20 for number in numbers)


def test_generator_is_reproducible_with_seed():
    first = generate_chi2_numbers(count=100, k_min=2, k_max=20, seed=123, spread="narrow")
    second = generate_chi2_numbers(count=100, k_min=2, k_max=20, seed=123, spread="narrow")
    assert [number.k for number in first] == [number.k for number in second]


def test_all_spread_modes_generate_valid_values():
    for mode in ("uniform", "narrow", "wide", "two_groups"):
        numbers = generate_chi2_numbers(
            count=100, k_min=2, k_max=40, seed=11, spread=mode
        )
        assert len(numbers) == 100
        assert all(2 <= number.k <= 40 for number in numbers)


def test_generator_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        generate_chi2_numbers(count=99)
    with pytest.raises(ValueError):
        generate_chi2_numbers(count=301)
    with pytest.raises(ValueError):
        generate_chi2_numbers(k_min=1.9)
    with pytest.raises(ValueError):
        generate_chi2_numbers(k_min=10, k_max=5)
    with pytest.raises(ValueError):
        generate_chi2_numbers(spread="unknown")


def test_fixed_k_range_produces_same_k():
    numbers = generate_chi2_numbers(count=100, k_min=5, k_max=5, seed=9)
    assert all(number.k == 5 for number in numbers)
