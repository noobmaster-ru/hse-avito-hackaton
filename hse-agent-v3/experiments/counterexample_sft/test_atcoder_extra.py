"""Synthetic regressions for optional post hoc rules, independent of submission data."""

import itertools
import math
import random
import unittest

import atcoder_extra as extra
import atcoder_oracles as original
from validators import InvalidInput


class ExtendedTests(unittest.TestCase):
    def test_primary_split_is_unchanged(self):
        self.assertEqual(len(original.HOLDOUT_SLUGS), 8)
        self.assertTrue(set(extra.EXTRA).isdisjoint(original.HOLDOUT_SLUGS))
        self.assertEqual(set(extra.LIMITS), set(extra.ORACLES))
        self.assertEqual(len(extra.ORACLES), 17)
        self.assertEqual(extra.evaluate("abc144_b", "100"), "No\n")
        with self.assertRaises(ValueError):
            original.evaluate("abc054_d", "1 1 1\n1 1 1")

    def test_inputs(self):
        cases = {
            "abc054_d": ("1 2 3\n2 3 55", "55", ["1 2 2\n1 1 1", "1 1 1\n11 1 1", "1 1 1\n1 1 101"]),
            "abc056_b": ("9 2 22", "11", ["0 2 1", "1 1 100001"]),
            "abc078_b": ("15 7 4", "1", ["14 7 4", "100001 1 1"]),
            "abc079_a": ("1888", "Yes", ["0111", "990", "10000"]),
            "abc097_b": ("65", "64", ["0", "1001"]),
            "abc172_f": ("2\n2 2", "0", ["2\n1 1000000000001", "2\n1", "1\n1"]),
            "abc179_b": ("3\n1 1\n4 4\n6 6", "Yes", ["2\n1 1\n1 1", "3\n2 2\n5 5\n7 7"]),
            "agc039_a": ("a\n1000000000", "500000000", ["A\n3", "a\n1000000001", "a" * 101 + "\n1"]),
            "arc082_a": ("4\n0 0 2 99999", "3", ["1\n100000", "2\n1", "1\n-1"]),
        }
        self.assertEqual(set(cases), set(extra.EXTRA))
        for slug, (good, answer, bad) in cases.items():
            self.assertEqual(extra.evaluate(slug, good), answer + "\n")
            for text in [*bad, "", good + "\n1"]:
                with self.subTest(slug=slug, text=text), self.assertRaises(InvalidInput):
                    extra.evaluate(slug, text)

    def test_nim_against_brute_force(self):
        for a, b, c in itertools.product(range(1, 17), range(1, 17), range(17)):
            expected = next((x for x in range(a) if (a - x) ^ (b + x) ^ c == 0), -1)
            text = f"3\n{a} {b} {c}" if c else f"2\n{a} {b}"
            self.assertEqual(extra.evaluate("abc172_f", text), str(expected) + "\n")

    def test_repeated_string_including_unary_and_crossing_boundaries(self):
        for width in range(1, 7):
            for chars in itertools.product("ab", repeat=width):
                s = "".join(chars)
                for k in range(1, 6):
                    cost = sum(len(list(g)) // 2 for _, g in itertools.groupby(s * k))
                    self.assertEqual(extra.evaluate("agc039_a", s + "\n" + str(k)), str(cost) + "\n")

    def test_mixing_against_all_subsets(self):
        rng = random.Random(23)
        for _ in range(80):
            n = rng.randrange(1, 8)
            ma, mb = rng.randrange(1, 11), rng.randrange(1, 11)
            d = math.gcd(ma, mb)
            ma, mb = ma // d, mb // d
            rows = [(rng.randrange(1, 11), rng.randrange(1, 11), rng.randrange(1, 101)) for _ in range(n)]
            options = []
            for size in range(1, n + 1):
                for taken in itertools.combinations(rows, size):
                    a, b, c = map(sum, zip(*taken))
                    if a * mb == b * ma:
                        options.append(c)
            text = f"{n} {ma} {mb}\n" + "\n".join(f"{a} {b} {c}" for a, b, c in rows)
            self.assertEqual(extra.evaluate("abc054_d", text), str(min(options, default=-1)) + "\n")
