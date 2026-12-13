"""Offline regression checks for paired benchmark evaluation and published evidence."""
import argparse
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_score as score
import judge
from judge_sandbox import InfrastructureError
from model_io import CONFIG, attempt_seed, fingerprint
from prepare_pairs import SYSTEM
from test_judge import ScriptedBox


def pair(key="id1", task="atcoder/agc004_a"):
    stdin, expected, code = "7 9 11\n", "63\n", "example math submission"
    return {"pair_id": key, "problem_id": task, "code": code, "code_sha256": score.text_digest(code), "split": "test",
            "published_witnesses": [{"case": "1", "stdin_sha256": score.text_digest(stdin),
                                     "expected_sha256": score.text_digest(expected)}]}


def prompt(row):
    return {"pair_id": row["pair_id"], "problem_id": row["problem_id"], "split": "test",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Problem statement:\nExample"
                         + "\n\nProposed Python solution:\n" + row["code"]}]}


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pair = pair()
        self.pairs = self.root / "pairs.jsonl"
        self.prompts = self.root / "prompts.jsonl"
        score.write_rows(self.pairs, [self.pair])
        score.write_rows(self.prompts, [prompt(self.pair)])
        self.protocol = {"pairs_sha256": judge.file_digest(self.prompts), "generation": CONFIG["generation"],
                         "seed": CONFIG["seed"]}
        self.p_id = fingerprint(self.protocol)

    def arm(self, name):
        path = self.root / (name + ".jsonl")
        rows = [{"pair_id": "id1", "model": name, "protocol_sha256": self.p_id, "attempt": a,
                 "seed": attempt_seed("id1", a), "stdin": "7 9 11\n" if a == 2 else "7 9 11"}
                for a in range(1, 6)]
        score.write_rows(path, rows)
        judge.save_json(path.with_suffix(".jsonl.meta.json"), {"protocol": self.protocol, "protocol_sha256": self.p_id,
                        "model": name, "adapter_sha256": "e" * 64 if name == "adapter" else None})
        return path, rows

    def test_published_cli_byte_exact_only_and_rerun(self):
        base, _ = self.arm("base")
        adapter, _ = self.arm("adapter")
        out = self.root / "out"
        args = ["benchmark_score.py", "published", "--pairs", str(self.pairs), "--prompts", str(self.prompts),
                "--baseline", str(base), "--adapter", str(adapter), "--out", str(out)]
        with patch("sys.argv", args), patch.object(score, "preflight", side_effect=AssertionError):
            for _ in range(2):
                self.assertEqual(score.main(), 0)
        summary = json.loads((out / "summary.json").read_bytes())
        stats = summary["arms"]["base"]
        self.assertEqual((stats["published_hit_at_1"]["numerator"], stats["published_hit_at_5"]["numerator"],
                          stats["unknown_candidates"]), (0, 1, 4))
        self.assertNotIn("success_at_5", stats)
        self.assertNotIn("valid", next(judge.records(out / "base.published.jsonl")))

    def test_missing_published_cases_stay_unknown_in_frozen_denominator(self):
        no_evidence = {**pair("id2"), "published_witnesses": []}
        pairs = {"id1": self.pair, "id2": no_evidence}
        rows = {(key, attempt): {"pair_id": key, "attempt": attempt, "stdin": "7 9 11\n"}
                for key in pairs for attempt in range(1, 6)}
        summary = score.published(self.root, pairs, {"base": rows, "adapter": rows})
        self.assertEqual(summary["coverage"]["pairs_with_published_witness"],
                         {"numerator": 1, "denominator": 2, "percent": 50.0})
        for arm, metrics in summary["arms"].items():
            for metric in ("published_hit_at_1", "published_hit_at_5"):
                self.assertEqual(metrics[metric], {"numerator": 1, "denominator": 2, "percent": 50.0})
            self.assertEqual(metrics["unknown_candidates"], 5)
            unknown = [row for row in judge.records(self.root / (arm + ".published.jsonl")) if row["pair_id"] == "id2"]
            self.assertEqual(len(unknown), 5)
            self.assertTrue(all(row["status"] == "unknown" and not row["has_published_witness"] for row in unknown))
        only_unknown = {slot: row for slot, row in rows.items() if slot[0] == "id2"}
        summary = score.published(self.root, {"id2": no_evidence}, {"base": only_unknown})
        self.assertEqual(summary["coverage"]["pairs_with_published_witness"]["percent"], 0)
        self.assertEqual(summary["arms"]["base"]["unknown_candidates"], 5)
        self.assertEqual(summary["arms"]["base"]["published_hit_at_5"]["denominator"], 1)

        # A statement-based oracle is independent of the dataset witness inventory.
        oracle = score.resolve_oracle(no_evidence)
        with patch.object(score, "open_box", return_value=contextlib.nullcontext(ScriptedBox([("success", "")]))):
            self.assertEqual(score.qualify(no_evidence, oracle, {})["verdict"], "qualified")

    def test_public_mapping_mutation_fails(self):
        self.pair["published_witnesses"][0]["stdin"] = "17\n"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            score.witness_hashes(self.pair)

    def test_freeze_validates_code_and_sampling_identity(self):
        scope = score.read_pairs(self.pairs, self.prompts)
        base, rows = self.arm("base")
        for changed in [rows[:-1], [rows[0], *rows[:-1]], [{**rows[0], "seed": 99}, *rows[1:]]]:
            score.write_rows(base, changed)
            with self.assertRaises(ValueError):
                score.read_arm(base, "base", scope, self.protocol["pairs_sha256"])
        score.write_rows(base, rows)
        with self.assertRaisesRegex(ValueError, "Prompt cohort"):
            score.read_arm(base, "base", scope, "f" * 64)
        row = prompt(self.pair)
        row["messages"][-1]["content"] += " changed"
        score.write_rows(self.prompts, [row])
        with self.assertRaisesRegex(ValueError, "does not present"):
            score.read_pairs(self.pairs, self.prompts)

    def test_new_success_needs_valid_input_and_completed_wrong_output(self):
        def oracle_fn(stdin):
            if stdin not in {"1\n", "2\n"}:
                raise ValueError("outside range")
            return stdin
        oracle = score.Oracle(oracle_fn, lambda expected, actual: expected.split() == actual.split(), 1, 1024**2)
        with patch.object(score, "open_box", side_effect=AssertionError):
            result = score.score_one(self.pair, {"stdin": "abc"}, oracle, {})
            self.assertEqual((result["verdict"], result["valid"]), ("invalid_input", False))
        for status, output, wanted in (("success", "8", "wrong_answer"), ("success", "1", "match"),
                                       ("time_limit", "", "time_limit"), ("runtime_error", "", "runtime_error")):
            box = ScriptedBox([("success", ""), (status, output)])
            with patch.object(score, "open_box", return_value=contextlib.nullcontext(box)):
                result = score.score_one(self.pair, {"stdin": "1\n"}, oracle, {})
                self.assertEqual((result["verdict"], result["valid"]), (wanted, True))

    def test_incomplete_qualification_withholds_metrics_then_resumes(self):
        arm, _ = self.arm("base")
        pairs = {"id1": self.pair}
        _, candidates = score.read_arm(arm, "base", pairs, self.protocol["pairs_sha256"])
        arms = {"base": candidates}
        args = argparse.Namespace(out=self.root / "run", pairs=self.pairs)
        with judge.run_dir(args, {}) as (root, sha), patch.object(score, "resolve_oracle", return_value=object()):
            with patch.object(score, "qualify", side_effect=InfrastructureError("worker unavailable")):
                summary = score.execute(root, pairs, arms, {}, sha, 0)
                self.assertEqual((summary["status"], summary["pending_slots"]), ("incomplete", 5))
                self.assertNotIn("metrics", summary["arms"]["base"])
            with patch.object(score, "qualify", return_value={"verdict": "qualified"}), patch.object(
                    score, "score_one", return_value={"verdict": "match", "valid": True}):
                summary = score.execute(root, pairs, arms, {}, sha, 0)
                self.assertEqual(summary["status"], "complete")
                self.assertEqual(summary["qualification_infrastructure_failures"], 1)


if __name__ == "__main__":
    unittest.main()
