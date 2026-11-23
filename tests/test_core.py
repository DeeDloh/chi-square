"""Тесты роли A. Запуск из корня проекта: python -m unittest discover tests"""
import unittest
import math

from fuzzylib import chi2, membership, possibility, necessity, compare_numbers


class TestFuzzy(unittest.TestCase):

    def test_invalid_k_is_rejected(self):
        for k in (float("nan"), float("inf"), -float("inf"), 1):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    chi2(k)
                with self.assertRaises(ValueError):
                    membership(k, 1)

    def test_membership_respects_support(self):
        self.assertEqual(membership(2, -1), 0.0)
        self.assertEqual(membership(2, 0), 1.0)
        self.assertEqual(membership(4, 0), 0.0)

    def test_large_k_has_finite_nested_cuts(self):
        a = chi2(10000)
        self.assertTrue(all(math.isfinite(x) for x in a.lefts + a.rights))
        self.assertTrue(all(x <= y for x, y in zip(a.lefts, a.lefts[1:])))
        self.assertTrue(all(x >= y for x, y in zip(a.rights, a.rights[1:])))
        self.assertEqual(a.lefts[-1], 9998)
        self.assertEqual(a.rights[-1], 9998)
        self.assertAlmostEqual(membership(10000, a.lefts[0]), 0.01)
        self.assertAlmostEqual(membership(10000, a.rights[0]), 0.01)

    def test_chi2(self):
        a = chi2(4)
        self.assertEqual(membership(4, 2), 1.0)
        self.assertAlmostEqual(a.lefts[-1], 2)
        self.assertAlmostEqual(membership(4, a.rights[0]), 0.01)
        self.assertAlmostEqual(chi2(2).lefts[0], 0)
        with self.assertRaises(ValueError):
            chi2(1)

    def test_arithmetic(self):
        a = chi2(4)
        b = chi2(8)
        self.assertAlmostEqual((a + b).lefts[-1], 8, places=5)
        self.assertAlmostEqual((b - a).lefts[-1], 4, places=5)
        self.assertAlmostEqual((a * b).lefts[-1], 12, places=5)
        self.assertAlmostEqual((b / a).lefts[-1], 3, places=5)
        self.assertAlmostEqual((a + 10).lefts[-1], 12, places=5)
        self.assertAlmostEqual(a.maximum(b).lefts[-1], 6, places=5)
        self.assertAlmostEqual(a.minimum(b).lefts[-1], 2, places=5)
        with self.assertRaises(ZeroDivisionError):
            a / chi2(2)

    def test_compare(self):
        small = chi2(3)
        big = chi2(60)
        self.assertEqual(possibility(big, small), 1.0)
        self.assertEqual(necessity(big, small), 1.0)
        self.assertEqual(possibility(small, big), 0.0)
        self.assertEqual(compare_numbers(small, big), -1)
        self.assertLess(necessity(chi2(8), chi2(6)), 1.0)


if __name__ == "__main__":
    unittest.main()
