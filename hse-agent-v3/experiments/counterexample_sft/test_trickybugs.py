"""Offline regression checks for the published raw mapping. Submissions are inert data."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

from trickybugs import atcoder_slug, digest, freeze, split_tasks


class CharacterTokenizer:
    chat_template = "offline character tokenizer"
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [ord(c) for message in messages for c in message["content"]]

    def encode(self, text, add_special_tokens):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def get_vocab(self):
        return {str(c): c for c in range(10)}


def rows(folder, name):
    return [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines()]


def example(root, index, sources=None, long_only=False):
    slug = f"fixture_{index}"
    problem = root / "problems" / f"p{index:05}"
    code_dir = problem / "buggy_programs" / "python"
    code_dir.mkdir(parents=True)
    codes = sources if sources is not None else {"sol_1.py": f"# inert contestant text {index}"}
    for name, text in codes.items():
        (code_dir / name).write_bytes(text.encode())
    (problem / "problem_description.txt").write_text(f"Independent fixture for task {index}.")
    case_dir = problem / "additional_test_cases"
    case_dir.mkdir()
    specs = {"long.in": b"2" * 300} if long_only else {"long.in": b"2" * 300, "small.in": b"2\r\n"}
    for name, contents in specs.items():
        (case_dir / name).write_bytes(contents)
        (case_dir / name.replace(".in", ".out")).write_bytes(b"right\n")
    (problem / "metainfo.json").write_text(json.dumps({
        "URL": f"https://atcoder.jp/contests/fixture/tasks/{slug}",
        "test_program_mapping": {k: list(codes) + ["sol_1.cpp"] for k in specs},
    }))
    return problem


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.src = self.work / "source"

    def build(self, out, **kwargs):
        return freeze(self.src, self.work / out, CharacterTokenizer(), reserved={"fixture_1"}, **kwargs)

    def test_exact_target_and_heldout_no_witness_length_leakage(self):
        example(self.src, 1, long_only=True)
        for i in range(2, 6):
            example(self.src, i)
        manifest = self.build("frozen")
        out = self.work / "frozen"
        self.assertTrue(manifest["ready_for_training"])
        self.assertEqual(manifest["test_known_targets"], {"included": 0, "total": 1})
        self.assertEqual(manifest["assignment"]["fixture_1"], "test")
        for r in rows(out, "train") + rows(out, "validation"):
            self.assertEqual(r["messages"][-1], {"role": "assistant", "content": "2\r\n"})
        prompt, = rows(out, "test_prompts")
        self.assertEqual(set(prompt), {"pair_id", "problem_id", "split", "messages"})
        self.assertEqual([m["role"] for m in prompt["messages"]], ["system", "user"])
        pair, = rows(out, "test_pairs")
        self.assertEqual((pair["pair_id"], pair["problem_archive_id"]), (prompt["pair_id"], "p00001"))
        witness, = pair["published_witnesses"]
        self.assertEqual((witness["case"], witness["stdin_sha256"], witness["expected"]),
                         ("long.in", digest(b"2" * 300), "right\n"))
        self.assertEqual(atcoder_slug("http://fixture.contest.atcoder.jp/tasks/fixture_1"), "fixture_1")

    def test_duplicate_sources_and_fixed_cap_before_labels(self):
        first = example(self.src, 1, {"sol_1.py": "# same", "sol_2.py": "# second", "sol_3.py": "# third"})
        for i in range(2, 7):
            example(self.src, i, {"copy.py": "# same", f"sol_{i}.py": f"# unique for {i}"})
        all_manifest = self.build("all")
        p = rows(self.work / "all", "provenance")
        self.assertEqual(len({r["code_sha256"] for r in p}), len(p))
        self.assertEqual(all_manifest["excluded"]["duplicate_source"], 5)
        m1 = self.build("small", test_per_problem=1)
        eval1 = rows(self.work / "small", "test_prompts")
        self.assertEqual(len(eval1), 1)
        self.assertEqual(m1["test_known_targets"]["included"], 1)
        (first / "additional_test_cases/small.in").write_bytes(b"9" * 400)
        m2 = self.build("changed", test_per_problem=1)
        self.assertEqual(eval1, rows(self.work / "changed", "test_prompts"))
        self.assertEqual(m2["test_known_targets"]["included"], 0)
        self.assertEqual(m1["included"]["test"], m2["included"]["test"])

    def test_nested_release_is_streamed_and_matches_extracted_tree(self):
        for i in range(1, 6):
            example(self.src, i)
        tarpath = self.work / "problems.tar.gz"
        with tarfile.open(tarpath, "w:gz") as archive:
            archive.add(self.src / "problems", arcname="./problems")
            unsafe = tarfile.TarInfo("../outside/p00001/metainfo.json")
            unsafe.size = 3
            archive.addfile(unsafe, io.BytesIO(b"bad"))
        outerpath = self.work / "TrickyBugs.zip"
        with zipfile.ZipFile(outerpath, "w") as archive:
            archive.write(tarpath, "problems.tar.gz")
            archive.writestr("__MACOSX/._problems.tar.gz", b"resource fork")
        a = self.build("extracted")
        b = freeze(outerpath, self.work / "zip", CharacterTokenizer(), reserved={"fixture_1"})
        self.assertEqual(a["outputs_sha256"], b["outputs_sha256"])
        self.assertEqual(b["archive_sha256"], digest(outerpath.read_bytes()))
        self.assertFalse((self.work / "outside").exists())

    def test_identical_statements_stay_together(self):
        items = {f"x{i}": {"statement": str(i)} for i in range(8)}
        items["x4"]["statement"] = " 2 "
        splits = split_tasks(items, {"x4"})
        self.assertEqual(splits["x2"], "test")
        self.assertEqual(set(splits.values()), {"train", "validation", "test"})

    def test_missing_named_files_are_logged_and_holdout_survives_without_labels(self):
        heldout = example(self.src, 1)
        for i in range(2, 7):
            example(self.src, i)
        baseline = self.build("baseline")
        holdout_cases = heldout / "additional_test_cases"
        (holdout_cases / "small.in").rename(holdout_cases / "another.in")
        (holdout_cases / "long.out").unlink()
        train_slug = next(k for k, v in baseline["assignment"].items() if v == "train")
        idx = int(train_slug.split("_")[-1])
        train_dir = self.src / "problems" / f"p{idx:05}" / "additional_test_cases"
        (train_dir / "small.out").unlink()
        (train_dir / "long.in").unlink()
        other_slug = next(k for k, v in baseline["assignment"].items() if v == "validation")
        idx = int(other_slug.split("_")[-1])
        (self.src / "problems" / f"p{idx:05}" / "additional_test_cases" / "long.in").unlink()

        after = self.build("incomplete")
        directory = self.work / "incomplete"
        self.assertEqual(after["assignment"], baseline["assignment"])
        self.assertEqual(rows(directory, "test_prompts"), rows(self.work / "baseline", "test_prompts"))
        self.assertEqual(rows(directory, "test_pairs")[0]["published_witnesses"], [])
        self.assertEqual(after["test_known_targets"], {"included": 0, "total": 1})
        self.assertEqual(after["excluded"]["all_mapped_cases_missing"], 1)
        self.assertEqual(after["source_counts"]["incomplete_mapped_cases"], 5)
        self.assertEqual(len(rows(directory, "validation")), 1)
        issues = rows(directory, "source_issues")
        self.assertEqual([(r["case"], r["missing_files"]) for r in issues if r["split"] == "test"],
                         [("long.in", ["long.out"]), ("small.in", ["small.in"])])
        self.assertTrue(all(i["source_files"] == ["sol_1.py"] for i in issues))


if __name__ == "__main__":
    unittest.main()
