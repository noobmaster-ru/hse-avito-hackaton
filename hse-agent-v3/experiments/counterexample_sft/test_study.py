"""Regression checks against the public, anonymized table. No network or Docker needed."""

from pathlib import Path
import tempfile
import unittest

from study import analyze


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.csv = Path(__file__).parent / "study" / "attempts.csv"
        cls.pairs = analyze.read_attempts(cls.csv)

    def test_population_and_totals(self):
        self.assertEqual(len(self.pairs), 75)
        rows = [r for p in self.pairs.values() for r in p["slots"].values()]
        self.assertEqual(len(rows), 1260)
        self.assertEqual(sum(r["verdict"] == "wrong_answer" for r in rows), 59)
        self.assertEqual(sum(r["verdict"] == "invalid_input" for r in rows), 549)
        for arm, expected in zip(analyze.COMMON, [(1, 16, 221), (4, 20, 186), (1, 6, 286)]):
            actual = tuple(
                sum(p[arm][k] for p in self.pairs.values()) for k in ("success_at_1", "success_at_5", "valid")
            )
            self.assertEqual(actual, expected)

    def test_repeated_hits_still_count_once(self):
        (pair,) = [v for k, v in self.pairs.items() if k.startswith("e30b4c0039")]
        self.assertEqual(pair["adapter"]["hits"], 2)
        self.assertEqual(pair["adapter"]["success_at_5"], 1)
        self.assertEqual(pair["coder_next"]["success_at_5"], 0)

    def test_damaged_table_is_rejected(self):
        raw = self.csv.read_text().splitlines()
        for data in [
            raw[:-1],
            raw + raw[1:2],
            [r.replace(",wrong_answer,", ",infrastructure_error,") for r in raw],
        ]:
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "broken.csv"
                path.write_text("\n".join(data) + "\n")
                with self.assertRaises(ValueError):
                    analyze.read_attempts(path)


if __name__ == "__main__":
    unittest.main()
