"""Regression cases for streaming a local CodeContests inventory. Sources are inert strings."""
import json
import tempfile
import unittest
from pathlib import Path

import inventory

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None


def example(contest, index="A"):
    return {
        "source": 2, "cf_contest_id": contest, "cf_index": index, "name": f"{contest}_{index}. Example",
        "description": "Count integers.", "input_file": "", "output_file": "",
        "public_tests": {"input": ["1\n10\n"], "output": ["1\n"]},
        "private_tests": {"input": ["1\n9\n"], "output": ["1\n"]},
        "generated_tests": {"input": ["1\n19\n"], "output": ["2\n"]},
        "incorrect_solutions": {"language": [1, 3, 2, 3], "solution": ["python2", "py\n", "cpp", "py2\n"]},
        "time_limit": {"seconds": 0, "nanos": 500_000_000}, "memory_limit_bytes": 256_000_000,
    }


class InventoryTests(unittest.TestCase):
    def test_alignment_limits_and_language(self):
        row = example(1553)
        task = inventory.make_task("1553A", row, {"source_split": "valid", "row": 17})
        self.assertEqual(task["solutions"], [{"index": 1, "code": "py\n"}, {"index": 3, "code": "py2\n"}])
        self.assertEqual(task["cpu_seconds"], .5)
        self.assertEqual(task["memory_bytes"], 256_000_000)
        self.assertEqual(task["provenance"]["time_limit"], row["time_limit"])
        self.assertEqual(task["provenance"]["problem_url"], "https://codeforces.com/problemset/problem/1553/A")
        self.assertEqual([(t["source"], t["index"]) for t in task["additional_tests"]],
                         [("private", 0), ("generated", 0)])
        for updates in ({"time_limit": None}, {"memory_limit_bytes": 0}, {"input_file": "contest.in"},
                        {"private_tests": {"input": ["1"], "output": []}},
                        {"incorrect_solutions": {"language": [3], "solution": []}}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                inventory.make_task("1553A", {**row, **updates}, {})

    def test_research_split_reproducibility(self):
        ids = sorted(inventory.supported_ids())
        assignment = inventory.research_splits(ids, 17)
        self.assertEqual(set(assignment.values()), {"train", "validation", "test"})
        self.assertEqual(assignment, inventory.research_splits(ids[::-1], 17))
        self.assertNotEqual(assignment, inventory.research_splits(ids, 18))
        with self.assertRaisesRegex(ValueError, "at least three"):
            inventory.research_splits(ids[:2], 17)
        for path, split in (("data/valid-00000-of-00001-123.parquet", "valid"),
                            ("validation/0000.parquet", "validation"), ("test.parquet", "test")):
            self.assertEqual(inventory.source_split(Path(path)), split)
        with self.assertRaises(ValueError):
            inventory.source_split(Path("train/test-000.parquet"))

    @unittest.skipUnless(pq, "requires pyarrow")
    def test_stream_shards_provenance_and_atomic_output(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "raw"
            source.mkdir()
            rows = [{**example(1552), "source": 1}, example(1551), example(1552), example(1553),
                    {**example(1560), "public_tests": {"input": ["1"], "output": []}}]
            pq.write_table(pa.Table.from_pylist(rows), source / "valid.parquet", row_group_size=2)
            out = Path(work) / "inventory"
            manifest = inventory.build(source, out, seed=7)
            tasks = [json.loads(line) for line in (out / "tasks.jsonl").read_text().splitlines()]
            self.assertEqual([t["problem_id"] for t in tasks], ["1551A", "1552A", "1553A"])
            self.assertEqual([t["provenance"]["row"] for t in tasks], [1, 2, 3])
            self.assertEqual({t["provenance"]["source_split"] for t in tasks}, {"valid"})
            self.assertEqual(manifest["research_split_counts"], {"train": 1, "validation": 1, "test": 1})
            self.assertEqual(manifest["inventory_sha256"], inventory.sha256(out / "tasks.jsonl"))
            self.assertEqual(manifest["source_shards"][0]["sha256"], inventory.sha256(source / "valid.parquet"))
            self.assertIn("unaligned", manifest["excluded"]["1560A"]["reason"])
            with self.assertRaises(FileExistsError):
                inventory.build(source, out, seed=8)
            pq.write_table(pa.Table.from_pylist([example(1551)]), source / "test.parquet")
            duplicate = Path(work) / "duplicate"
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                inventory.build(source, duplicate, seed=7)
            self.assertFalse(duplicate.exists())


if __name__ == "__main__":
    unittest.main()
