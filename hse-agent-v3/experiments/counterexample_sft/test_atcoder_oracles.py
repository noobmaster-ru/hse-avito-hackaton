"""Independent math controls for the declared AtCoder execution cohort."""
import itertools
import unittest

from atcoder_oracles import HOLDOUT_SLUGS, LIMITS, evaluate, outputs_match


class AtCoderOracleTests(unittest.TestCase):
    def test_answers_and_limits(self):
        cases = {
            "abc129_a": [("3 9 2", "5"), ("100 100 100", "200")],
            "abc135_b": [("2\n2 1", "YES"), ("4\n2 3 1 4", "NO")],
            "abc144_b": [("1", "Yes"), ("81", "Yes"), ("53", "No")],
            "abc150_a": [("1 500", "Yes"), ("1 501", "No"), ("100 100000", "No")],
            "abc157_c": [("1 0", "0"), ("3 2\n2 3\n2 3", "130"),
                         ("2 1\n1 0", "-1"), ("1 2\n1 2\n1 3", "-1")],
            "abc169_c": [("1 0.29", "0"), ("100 0.29", "29"),
                         ("1000000000000000 9.99", "9990000000000000")],
            "agc004_a": [("3 5 7", "15"), ("3 4 5", "0")],
            "agc014_a": [("4 4 4", "-1"), ("3 3 3", "0"), ("4 8 12", "2")],
        }
        self.assertEqual(set(cases), set(HOLDOUT_SLUGS))
        self.assertEqual(set(LIMITS), set(cases))
        for slug, examples in cases.items():
            for stdin, answer in examples:
                with self.subTest(slug=slug, stdin=stdin):
                    self.assertEqual(evaluate(slug, stdin), answer + "\n")

    def test_invalid_inputs(self):
        invalid = {
            "abc129_a": ["0 1 2", "1  2 3", "1 2 3\n4"],
            "abc135_b": ["2\n1 1", "3 1 2 3", "1\n1", "2\n1 3"],
            "abc144_b": ["101", "８", "81\n\n"],
            "abc150_a": ["101 1", "1 100001"],
            "abc157_c": ["0 1\n1 1", "1 1\n2 0", "1 2\n1 1", "2 6"],
            "abc169_c": ["12 8.1", "1 10.00", "1000000000000001 0.00", "1 nan", "+1 2.00"],
            "agc004_a": ["1 2 3", "2 2 1000000001"],
            "agc014_a": ["0 4 4"],
        }
        for slug, examples in invalid.items():
            for stdin in examples:
                with self.subTest(slug=slug, stdin=stdin), self.assertRaises(ValueError):
                    evaluate(slug, stdin)
        with self.assertRaises(ValueError):
            evaluate("unknown", "1")

    def test_single_swap_against_all_small_permutations(self):
        for size in range(2, 6):
            target = tuple(range(1, size + 1))
            reachable = {target}
            for i, j in itertools.combinations(range(size), 2):
                moved = list(target)
                moved[i], moved[j] = moved[j], moved[i]
                reachable.add(tuple(moved))
            for perm in itertools.permutations(target):
                stdin = f"{size}\n" + " ".join(map(str, perm))
                self.assertEqual(evaluate("abc135_b", stdin), "YES\n" if perm in reachable else "NO\n")

    def test_cuboid_difference_against_every_planar_cut(self):
        for dims in itertools.product(range(2, 8), repeat=3):
            differences = []
            for axis, length in enumerate(dims):
                area = dims[(axis + 1) % 3] * dims[(axis + 2) % 3]
                differences.extend(abs(length - 2 * cut) * area for cut in range(1, length))
            self.assertEqual(evaluate("agc004_a", " ".join(map(str, dims))), f"{min(differences)}\n")

    def test_output_format(self):
        self.assertTrue(outputs_match("abc135_b", "YES\n", "\tYES\r\n"))
        for actual in ("Yes", "Y E S", "YES 0", "YES\u00a0"):
            self.assertFalse(outputs_match("abc135_b", "YES\n", actual))


if __name__ == "__main__":
    unittest.main()
