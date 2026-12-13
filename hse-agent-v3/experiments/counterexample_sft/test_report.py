"""Synthetic regressions for fixed-cohort reporting. No model or Docker needed."""
import unittest

from experiments.counterexample_sft import report


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.plan = [
            {"pair_id": name, "problem_id": "shared", "split": "test"} for name in ("p1", "p2", "p3")
        ]
        self.arms = {
            model: [dict(pair_id=pair["pair_id"], model=model, attempt=i, seed=i, stdin=f"{i}\n",
                         protocol_sha256="a" * 64, judge_sha256="c" * 64,
                         verdict="match", valid=True, stdout="1", expected="1")
                    for pair in self.plan for i in report.ATTEMPTS]
            for model in ("base", "adapter")
        }

    def test_denominators_first_candidate_and_paired_examples(self):
        self.arms["base"][0].update(verdict="wrong_answer", stdout="0")
        self.arms["adapter"][9].update(verdict="wrong_answer", stdout="0")
        self.arms["adapter"][0].update(verdict="invalid_input", valid=False, stdin="explanation")
        self.arms["base"][1].update(verdict="time_limit", valid=True)
        for rows in self.arms.values():
            rows.reverse()  # The first measured draw has attempt ID 1 even after reshuffling.
        summary, pairs, pending = report.summarize(self.plan, self.arms)
        self.assertFalse(pending)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(summary["problems"], 1)
        self.assertEqual(summary["arms"]["base"]["metrics"]["success_at_1"], report.ratio(1, 3))
        self.assertEqual(summary["arms"]["adapter"]["metrics"]["success_at_1"], report.ratio(0, 3))
        self.assertEqual(summary["arms"]["adapter"]["metrics"]["success_at_5"], report.ratio(1, 3))
        self.assertEqual(summary["arms"]["adapter"]["metrics"]["valid_candidates"], report.ratio(14, 15))
        self.assertAlmostEqual(summary["delta_percentage_points"]["valid_candidates"], -100 / 15)
        self.assertEqual(summary["examples"]["helped"]["adapter"]["attempt"], 5)
        self.assertEqual(summary["examples"]["hurt"]["pair_id"], "p1")
        self.assertEqual(summary["examples"]["both_missed"]["pair_id"], "p3")

    def test_infrastructure_and_missing_slots_withhold_metrics(self):
        self.arms["base"][0].update(verdict="infrastructure_error", valid=None, infrastructure_history=[{}])
        self.arms["adapter"].pop()
        summary, _, pending = report.summarize(self.plan, self.arms)
        self.assertEqual([(r["model"], r["pair_id"], r["attempt"]) for r in pending],
                         [("base", "p1", 1), ("adapter", "p3", 5)])
        self.assertEqual(summary["arms"]["base"]["infrastructure_failures"], 1)
        self.assertNotIn("metrics", summary["arms"]["base"])

    def test_statement_only_effect_uses_paired_successes_and_seed(self):
        name = "adapter_statement_only"
        self.arms[name] = [dict(row, model=name) for row in self.arms["adapter"]]
        self.arms[name][0]["verdict"] = "wrong_answer"
        self.arms["adapter"][5]["verdict"] = "wrong_answer"
        self.arms["adapter"][14]["verdict"] = "wrong_answer"
        summary, _, pending = report.summarize(self.plan, self.arms)
        self.assertFalse(pending)
        self.assertEqual((summary["code_helped_at_5"], summary["code_hurt_at_5"]), (2, 1))
        self.assertAlmostEqual(summary["code_effect_percentage_points"]["success_at_5"], 100 / 3)
        self.assertIn("Только условие", report.markdown(summary))
        self.arms[name][0]["seed"] = 42
        with self.assertRaisesRegex(ValueError, "seed"):
            report.summarize(self.plan, self.arms)

    def test_recovered_infrastructure_is_one_slot(self):
        original = self.arms["base"][0]
        self.arms["base"].insert(0, dict(original, verdict="infrastructure_error", valid=None))
        summary, _, pending = report.summarize(self.plan, self.arms)
        self.assertFalse(pending)
        self.assertEqual(summary["arms"]["base"]["infrastructure_failures"], 1)
        self.assertEqual(summary["arms"]["base"]["metrics"]["valid_candidates"], report.ratio(15, 15))
        self.arms["base"][0]["stdin"] = "different"
        with self.assertRaisesRegex(ValueError, "changed sample"):
            report.summarize(self.plan, self.arms)

    def test_mismatched_seed_or_protocol(self):
        self.arms["adapter"][0]["protocol_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "protocol"):
            report.summarize(self.plan, self.arms)
        self.arms["adapter"][0].update(protocol_sha256="a" * 64, seed=7)
        with self.assertRaisesRegex(ValueError, "seed"):
            report.summarize(self.plan, self.arms)
