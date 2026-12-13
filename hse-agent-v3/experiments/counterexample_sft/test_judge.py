"""Regression cases for judge accounting. No third-party program is executed."""
import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import judge
from judge_sandbox import InfrastructureError
from harness.runtime.sandbox import Execution


class ScriptedBox:
    metadata = {"container_id": "synthetic", "image_id": "synthetic"}

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)

    def perform(self, phase, role, language, data):
        status, stdout = next(self.outcomes)
        return Execution(status, stdout.encode(), b"", {"exit_code": 0 if status == "success" else 1})


def case(stdin, stdout):
    return {"stdin": stdin, "stdout": stdout}


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.task = {"problem_id": "1553A", "cpu_seconds": 1, "memory_bytes": 64 * 2**20,
                     "public_tests": [case("1\n10\n", "1\n")],
                     "additional_tests": [case("1\n10", "1"), case("1\n9\n", "1")]}

    def test_requires_normal_exit_on_extra_test_and_all_public(self):
        public, extra, skipped = judge.qualify_tests(self.task, 64)
        self.assertEqual(len(extra), 1)
        self.assertEqual(skipped["duplicate_or_public"], 1)
        for public_result, extra_result, verdict in [
            (("success", "0"), ("success", "0"), "public_wrong_answer"),
            (("success", "1"), ("runtime_error", ""), "no_witness_in_budget"),
            (("success", "1"), ("time_limit", ""), "no_witness_in_budget"),
            (("success", "1"), ("success", "1"), "no_witness_in_budget"),
            (("success", "1"), ("success", "0"), "verified"),
        ]:
            with self.subTest(verdict=verdict, extra=extra_result):
                box = ScriptedBox([("success", ""), public_result, extra_result])
                with patch("judge.open_box", return_value=contextlib.nullcontext(box)):
                    record = judge.mine_solution(self.task, "example", (public, extra), {})
                self.assertEqual(record["verdict"], verdict)

    def test_disagreeing_oracle_disqualifies(self):
        self.task["additional_tests"][1]["stdout"] = "0"
        with self.assertRaisesRegex(ValueError, "oracle disagrees"):
            judge.qualify_tests(self.task, 64)

    def test_derived_witness_keeps_original_case_index_and_skips_public(self):
        self.task["additional_tests"] = [case("3\n10\n9\n23\n", "1\n1\n2\n"),
                                         case("not an input", "0")]
        _, extra, skipped = judge.qualify_tests(self.task, 4)
        compact = [t for t in extra if "case_index" in t]
        self.assertEqual([(t["stdin"], t["case_index"], t["dataset_stdout"]) for t in compact],
                         [("1\n9\n", 1, "1"), ("1\n23\n", 2, "2")])
        self.assertTrue(any(key.startswith("invalid_extra: ") for key in skipped))

    @unittest.skipUnless(os.environ.get("V3_DOCKER_TESTS") == "1", "requires designated Linux judge")
    def test_contest_sandbox_known_witness_replayed(self):
        settings = judge.preflight()
        code = "for _ in range(int(input())):\n    print(int(input()) // 10)\n"
        public, extra, _ = judge.qualify_tests(self.task, 4)
        result = judge.mine_solution(self.task, code, (public, extra), settings)
        self.assertEqual(result["verdict"], "verified")
        witness = result["additional"][-1]
        self.assertEqual((witness["stdout"], witness["expected"]), ("0\n", "1\n"))
        score = judge.score_one({**self.task, "code": code}, {"stdin": witness["stdin"]}, settings)
        self.assertEqual((score["valid"], score["verdict"]), (True, "wrong_answer"))
        self.assertNotEqual(score["environment"]["container_id"], result["environment"]["container_id"])

    def test_invalid_candidate_does_not_execute(self):
        with patch("judge.open_box", side_effect=AssertionError):
            result = judge.score_one(self.task, {"stdin": "Here is my answer!"}, {})
        self.assertEqual((result["valid"], result["verdict"]), (False, "invalid_input"))

    def test_failed_infrastructure_resumes_exact_slot(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "observations").mkdir()
            def fail():
                raise InfrastructureError("missing worker")
            bad = judge.checkpoint(folder, "slot", fail, 1)
            self.assertEqual((bad["verdict"], len(bad["infrastructure_history"])), ("infrastructure_error", 2))
            good = judge.checkpoint(folder, "slot", lambda: {"verdict": "match"}, 1)
            self.assertEqual((good["verdict"], len(good["infrastructure_history"])), ("match", 2))
            cached = judge.checkpoint(folder, "slot", fail, 1)
            self.assertEqual(good, cached)


if __name__ == "__main__":
    unittest.main()
