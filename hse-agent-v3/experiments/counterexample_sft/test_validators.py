"""Regression controls for the pilot's trusted judges. No participant code runs."""

import itertools
import unittest

from experiments.counterexample_sft.validators import InvalidInput, judge_input, outputs_equal, split_cases, supported_ids


class ValidatorTests(unittest.TestCase):
    def test_known_answers_and_registry_coverage(self):
        controls = {
            "1551A": ("4\n1\n2\n3\n1000000000", "1 0\n0 1\n1 1\n333333334 333333333"),
            "1551B1": ("4\na\naaaaa\nabcdef\nabaca", "0\n1\n3\n2"),
            "1551C": ("3\n3\nbac\naaada\ne\n1\nab\n2\na\na", "3\n0\n2"),
            "1551D1": ("4\n3 2 0\n3 2 1\n2 3 2\n2 3 3", "NO\nYES\nYES\nNO"),
            "1552A": ("2\n3\naba\n4\nddba", "2\n4"),
            "1553A": ("4\n8\n9\n19\n1000000000", "0\n1\n2\n100000000"),
            "1553D": ("3\na\na\nabc\nb\nabc\na", "YES\nNO\nYES"),
            "1560A": ("3\n1\n9\n1000", "1\n14\n1666"),
            "1560B": ("3\n2 5 1\n1 2 3\n4 6 3", "4\n-1\n-1"),
            "1560C": ("4\n1\n4\n11\n1000000000", "1 1\n2 1\n2 4\n31623 14130"),
            "1562A": ("3\n4 4\n1 10\n8 10", "0\n4\n2"),
            "1566A": ("3\n4 6\n3 7\n1 1", "2\n3\n1"),
            "1575A": ("4 2\nAA\nBA\nAZ\nBZ", "3 1 4 2"),
            "1579A": ("3\nBA\nABC\nBBAC", "YES\nNO\nYES"),
            "1582A": ("2\n1 1 1\n1 1 2", "0\n1"),
            "1585A": ("3\n1\n0\n3\n1 1 1\n4\n1 0 0 1", "1\n12\n-1"),
            "1593A": ("3\n0 0 0\n10 0 2\n3 5 5", "1 1 1\n0 11 9\n3 1 1"),
        }
        self.assertEqual(set(controls), supported_ids())
        for task, (stdin, expected) in controls.items():
            with self.subTest(task=task):
                self.assertEqual(judge_input(task, stdin), expected + "\n")

    def test_task_specific_input_contracts(self):
        invalids = {
            "1551A": ["1\n0"],
            "1551B1": ["1\nAa", "1\n" + "a" * 51],
            "1551C": ["1\n2\nab\nf", "1\n2\n" + "a" * 400000 + "\nb"],
            "1551D1": ["1\n2 3 4", "1\n1 1 0", "1\n0 2 0"],
            "1552A": ["1\n2\na", "1\n2\naB"],
            "1553A": ["0\n5", "1\n0", "1\n9\n8", "1 9", "1\n99.0"],
            "1553D": ["2\n" + ("z" * 100000 + "\n") * 3 + "a"],
            "1560A": ["1\n1001"],
            "1560B": ["1\n1 1 3", "1\n1 2 100000001"],
            "1560C": ["101\n" + "1\n" * 101],
            "1562A": ["1\n5 4"],
            "1566A": ["1\n4"],
            "1575A": ["2 2\nAB\nAB", "2 500001\nA", "1 2\nAb"],
            "1579A": ["1\nACZ"],
            "1582A": ["1\n0 1 2"],
            "1585A": ["1\n3\n0 1", "1\n2\n0 2"],
            "1593A": ["1\n0 0 -1"],
        }
        for task, candidates in invalids.items():
            for stdin in candidates:
                with self.subTest(task=task), self.assertRaises(InvalidInput):
                    judge_input(task, stdin)
        for stdin in ("\n1\n9", "1\n9\n\n", "explanation\n1\n9", "```\n1\n9\n```", "１\n9"):
            with self.assertRaises(InvalidInput):
                judge_input("1553A", stdin)

    def test_backspace_against_all_keystrokes(self):
        alphabet = "ab"
        words = ["".join(w) for k in range(1, 6) for w in itertools.product(alphabet, repeat=k)]
        for source in words:
            reachable = {""}
            for c in source:
                reachable = {word + c for word in reachable} | {word[:-1] for word in reachable}
            for target in words:
                observed = judge_input("1553D", f"1\n{source}\n{target}") == "YES\n"
                self.assertEqual(observed, target in reachable, (source, target))

    def test_maximum_remainder_by_exhaustive_search(self):
        for r in range(1, 30):
            for l in range(1, r + 1):
                direct = max(a % b for a in range(l, r + 1) for b in range(l, a + 1))
                self.assertEqual(int(judge_input("1562A", f"1\n{l} {r}")), direct)

    def test_comparator_accepts_semantic_equals(self):
        self.assertTrue(outputs_equal("1553D", "Yes no\n", "YES\nNO"))
        self.assertTrue(outputs_equal("1593A", " 03 -0 +005\n", "3 0 5"))
        self.assertFalse(outputs_equal("1553A", "3.0", "3"))
        self.assertFalse(outputs_equal("1553A", "3 5", "3"))
        self.assertFalse(outputs_equal("1579A", "yes!", "YES"))

    def test_extracting_multiline_cases_validates_parent_before_yield(self):
        examples = list(split_cases("1553D", "2\r\nabc\r\na\r\nab\r\na\r\n"))
        self.assertEqual(examples, [("1\nabc\na\n", "YES\n"), ("1\nab\na\n", "NO\n")])
        self.assertEqual(list(split_cases("1575A", "2 1\nZ\nA")), [("2 1\nZ\nA\n", "2 1\n")])
        with self.assertRaises(InvalidInput):
            next(split_cases("1553A", "2\n99\n-1"))
