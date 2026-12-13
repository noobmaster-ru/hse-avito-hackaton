"""Offline regression tests for cohort construction and independent Codeforces oracles."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import external_eval as ext
from test_prepare_pairs import Tokenizer


# Small independently constructed examples, one complete packed input per problem.
EXAMPLES = {
    "2031A": ("2\n3\n3 2 2\n2\n1 1\n", "1\n0"),
    "2037A": ("2\n3\n3 3 3\n4\n2 1 1 2\n", "1\n2"),
    "2044C": ("2\n2 4 1 3\n8 1 1 1\n", "4\n3"),
    "2049A": ("3\n1\n0\n3\n0 4 2\n4\n1 0 0 2\n", "0\n1\n2"),
    "2051A": ("2\n1\n8\n10\n2\n8 3\n100 5\n", "8\n6"),
    "2051B": ("3\n3 3 1 2\n6 3 1 2\n8 3 1 2\n", "1\n3\n4"),
}


class TransferTests(unittest.TestCase):
    def test_packed_examples_and_validator(self):
        for tid, (stdin, expected) in EXAMPLES.items():
            with self.subTest(tid=tid):
                result = ext.expected_output("CF-" + tid, stdin)
                self.assertTrue(ext.outputs_match(expected, result))
                self.assertFalse(ext.outputs_match(expected + " 42", result))
                with self.assertRaises(ext.InvalidInput):
                    ext.expected_output("CF-" + tid, stdin + "4\n")
        for pid, stdin in [
            ("CF-2031A", "1\n3\n2 1 2"), ("CF-2031A", "1\n2\n3 2"),
            ("CF-2037A", "1\n2\n0 1"), ("CF-2051B", "1\n1000000000 1 1 1000001"),
            ("CF-2049A", "11\n" + ("50\n" + " ".join(["0"] * 50) + "\n") * 11),
        ]:
            with self.assertRaises(ext.InvalidInput):
                ext.expected_output(pid, stdin)

    def test_2037a_uses_the_current_array_length_for_each_value(self):
        self.assertEqual(ext.expected_output("CF-2037A", "2\n3\n3 3 2\n1\n1\n"), "1\n0\n")
        for sample in ("1\n1\n4\n", "2\n4\n4 4 2 2\n2\n1 3\n", "1\n3\n1 2 20"):
            with self.subTest(sample=sample), self.assertRaises(ext.InvalidInput):
                ext.expected_output("CF-2037A", sample)

    def test_journey_against_direct_walk(self):
        for a,b,c in itertools.product((1,2,4), repeat=3):
            total = days = 0
            for target in range(1, 21):
                while total < target:
                    total += (a,b,c)[days % 3]
                    days += 1
                self.assertEqual(ext.expected_output("CF-2051B", f"1\n{target} {a} {b} {c}"), f"{days}\n")

    def test_cohort_sample_reproducibility_and_no_atcoder_code_overlap(self):
        probs = [dict(problem_id=tid, prompt="Statement " + tid, time_limit_ms=1000, memory_limit_mb=256,
                      url="https://example.test/" + tid, examples=[list(ex)]) for tid, ex in EXAMPLES.items()]
        base = dict(problem_id="2031A", type="wrong_submission", language="PyPy 3-64",
                    verdict="WRONG_ANSWER on test 12")
        subs = [dict(base, id=i+1, source=s) for i,s in enumerate(("already-trained", "source-b", "source-b", "source-c"))]
        subs.extend([dict(base, id=8, source="cpp", language="C++17"), dict(base, id=10, source="wrong-sample",
                    verdict="WRONG_ANSWER on test 1"), dict(base, id=11, source="slow", verdict="TIME_LIMIT_EXCEEDED on test 8")])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("train.jsonl", "validation.jsonl", "test_prompts.jsonl"):
                row = dict(pair_id=name, messages=[dict(role="system", content="system"), dict(role="user",
                           content=ext.PREFIX + "other problem" + ext.SEPARATOR + "already-trained")])
                (root / name).write_text(json.dumps(row) + "\n")
            excluded = ext.read_exclusions(root)
            a, b = root / "a", root / "b"
            summary = ext.prepare(probs, subs, Tokenizer(), a, 2, excluded, {})
            ext.prepare(probs[::-1], subs[::-1], Tokenizer(), b, 2, excluded, {})
            self.assertEqual((a / "test_pairs.jsonl").read_bytes(), (b / "test_pairs.jsonl").read_bytes())
            stats = summary["counts_by_problem"]["CF-2031A"]
            self.assertEqual((stats["selected"], stats["atcoder_overlap"], stats["duplicate_source"]), (2,1,1))
            rows = list(ext.read_rows(a / "test_pairs.jsonl"))
            self.assertEqual({row["code"] for row in rows}, {"source-b", "source-c"})
            prompts = list(ext.read_rows(a / "test_prompts.jsonl"))
            self.assertEqual([p["pair_id"] for p in prompts], [r["pair_id"] for r in rows])
            for prompt in prompts:
                self.assertEqual([m["role"] for m in prompt["messages"]], ["system", "user"])
                self.assertNotIn("verdict", prompt)
            probs[0]["examples"] = [[EXAMPLES["2031A"][0], "9000"]]
            with self.assertRaisesRegex(ValueError, "disagrees"):
                ext.prepare(probs, subs, Tokenizer(), root / "bad", 10, excluded, {})
            self.assertFalse((root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
