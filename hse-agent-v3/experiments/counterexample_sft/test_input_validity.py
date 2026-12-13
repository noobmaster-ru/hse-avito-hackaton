"""Both platforms, paired attempts, and unsupported tasks in the offline input validator."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_score as benchmark
import input_validity
import judge
from model_io import CONFIG, attempt_seed, fingerprint
from test_benchmark_score import pair, prompt


class InputValidityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cohort(self, name, ids, samples):
        frozen = self.root / name
        output = self.root / "samples" / name
        frozen.mkdir()
        output.mkdir(parents=True)
        pairs = [pair("id" + str(i), tid) for i, tid in enumerate(ids)]
        benchmark.write_rows(frozen / "test_pairs.jsonl", pairs)
        prompts_path = frozen / "test_prompts.jsonl"
        benchmark.write_rows(prompts_path, map(prompt, pairs))
        protocol = {"pairs_sha256": judge.file_digest(prompts_path), "generation": CONFIG["generation"],
                    "seed": CONFIG["seed"]}
        pid = fingerprint(protocol)
        for arm, texts in samples.items():
            dest = output / (arm + ".jsonl")
            benchmark.write_rows(dest, [
                {"pair_id": p["pair_id"], "model": arm, "protocol_sha256": pid, "attempt": a,
                 "seed": attempt_seed(p["pair_id"], a), "stdin": text}
                for p in pairs for a, text in enumerate(texts, 1)])
            judge.save_json(dest.with_suffix(".jsonl.meta.json"),
                            {"protocol": protocol, "protocol_sha256": pid, "model": arm,
                             "adapter_sha256": "c" * 64 if arm.startswith("adapter") else None})
        return frozen, output

    def test_extended_metrics_never_replace_the_predeclared_cohort(self):
        self.cohort("atcoder", ["atcoder/abc144_b", "atcoder/abc097_b"], {
            "base": ["101"] * 5, "adapter": ["2"] * 5})
        self.cohort("codeforces", ["CF-2037A"], {
            "base": ["1\n1\n1"] * 5, "adapter": ["1\n1\n4"] * 5})
        primary = input_validity.assess(self.root)
        extended = input_validity.assess(self.root, include_extra=True)
        self.assertEqual(primary, json.loads((self.root / "input-validity.json").read_text()))
        self.assertEqual(extended, json.loads((self.root / "input-validity-extended.json").read_text()))
        self.assertEqual(extended["cohorts"]["codeforces"], primary["cohorts"]["codeforces"])
        self.assertEqual(primary["cohorts"]["atcoder"]["arms"]["base"]["valid_candidates"]["numerator"], 0)
        self.assertEqual(extended["cohorts"]["atcoder"]["arms"]["base"]["valid_candidates"]["numerator"], 5)
        self.assertEqual(extended["scope"], "post_hoc_extended_atcoder")
        p = {"problem_id": "atcoder/abc097_b"}
        self.assertIsNone(benchmark.resolve_oracle(p))
        self.assertEqual(benchmark.resolve_oracle(p, include_extra=True).expected("101"), "100\n")

    def test_real_math_validators_without_submission_execution(self):
        self.cohort("atcoder", ["atcoder/agc004_a", "atcoder/unknown"], {
            "base": ["2 3 4", "", "7 9 11\n", "3 4 5 6", "0 0 0"],
            "adapter": ["invalid", "7 9 11\n", "3 3 7", "3 3 1", "extra"]})
        self.cohort("codeforces", ["CF-2031A"], {
            "base": ["1\n2\n1 2", "", "1\n2\n2 1", "3 4", ""],
            "adapter": ["1\n1\n1\n"] * 5})
        with patch.object(benchmark, "open_box", side_effect=AssertionError), patch.object(
                benchmark, "preflight", side_effect=AssertionError), patch.object(benchmark, "observe", side_effect=AssertionError):
            for _ in range(2):
                result = input_validity.assess(self.root)
        self.assertEqual(result, json.loads((self.root / "input-validity.json").read_text()))
        at, cf = (result["cohorts"][k] for k in ("atcoder", "codeforces"))
        self.assertEqual(at["coverage"]["pairs"]["denominator"], 2)
        self.assertEqual(at["coverage"]["uncovered_problem_ids"], ["atcoder/unknown"])
        self.assertEqual(set(at["per_pair"]), {"id0"})
        for cohort, arm, counts in ((at, "base", (2, 1, 1)), (at, "adapter", (2, 0, 1)),
                                    (cf, "base", (1, 0, 1)), (cf, "adapter", (5, 1, 1))):
            metrics = cohort["arms"][arm]
            self.assertEqual({k: (v["numerator"], v["denominator"]) for k, v in metrics.items()},
                             dict(zip(("valid_candidates", "valid_input_at_1", "valid_input_at_5"),
                                      zip(counts, (5, 1, 1)))))
        self.assertEqual(cf["per_pair"]["id0"]["base_valid_attempts"], [3])

    def test_empty_coverage_and_partial_candidate_set(self):
        dirs = self.cohort("atcoder", ["atcoder/missing"], {arm: [""] * 5 for arm in ("base", "adapter")})
        result = input_validity.measure(*dirs, "atcoder")
        self.assertEqual((result["status"], result["arms"], result["coverage"]["pairs"]["percent"]),
                         ("no_covered_pairs", {}, 0))
        base = dirs[1] / "base.jsonl"
        benchmark.write_rows(base, list(judge.records(base))[:4])
        with self.assertRaisesRegex(ValueError, "Incomplete base"):
            input_validity.measure(*dirs, "atcoder")

    def test_statement_only_generations_must_share_the_adapter(self):
        arm = "adapter_statement_only"
        frozen, samples = self.cohort("codeforces", ["CF-2031A"], {
            "base": [""] * 5, "adapter": ["1\n1\n1\n"] * 5, arm: [""] * 5})
        result = input_validity.measure(frozen, samples, "codeforces")
        self.assertEqual(result["arms"][arm]["valid_candidates"]["numerator"], 0)
        sidecar = samples / (arm + ".jsonl.meta.json")
        meta = json.loads(sidecar.read_text())
        judge.save_json(sidecar, {**meta, "adapter_sha256": "a" * 64})
        with self.assertRaisesRegex(ValueError, "same adapter"):
            input_validity.measure(frozen, samples, "codeforces")


if __name__ == "__main__":
    unittest.main()
