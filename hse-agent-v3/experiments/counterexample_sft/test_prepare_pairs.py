"""Offline preparation tests using synthetic observations and reversible character tokenization."""
import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import judge
import prepare_pairs as prep
from validators import judge_input


class Tokenizer:
    chat_template = "synthetic"
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [ord(c) for message in messages for c in message["content"]]

    def encode(self, text, add_special_tokens):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


def observed_case(test, verdict, stdout):
    return {**test, "verdict": verdict, "stdout": stdout, "stderr": "",
            "metrics": {"exit_code": 0, "container_id": "fixture"}}


def observations(task, code, tests, settings):
    public, additional = tests
    return {"verdict": "verified", "environment": {"container_id": "fixture", "image_id": settings["image"]},
            "build": observed_case({}, "success", ""),
            "public": [observed_case(t, "match", t["expected"]) for t in public],
            "additional": [observed_case(additional[0], "wrong_answer", "987654321\n")]}


def sample_task(tid, split, sources, witness):
    def case(stdin):
        return {"stdin": stdin, "stdout": judge_input(tid, stdin)}
    return {"problem_id": tid, "statement": f"Public statement for {tid}.", "split": split,
            "cpu_seconds": 1.0, "memory_bytes": 64 * 2**20, "public_tests": [case("1\n3\n")],
            "additional_tests": [case(witness)], "solutions": [{"index": n, "code": s} for n, s in enumerate(sources)]}


class PreparationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work / "mine"
        self.tokenizer = Tokenizer()
        self.base = {"base": {"repo": "fixture", "revision": "1"}}
        self.tasks = [
            sample_task("1553A", "train", ["source-train", "copy"], "1\n9\n"),
            sample_task("1560C", "validation", ["source-val"], "1\n9\n"),
            sample_task("1560A", "test", ["copy"], "99\n" + "17\n" * 99),
        ]
        tasks = self.work / "tasks.jsonl"
        with tasks.open("w") as stream:
            for task in self.tasks:
                judge.write_line(stream, task)
        args = argparse.Namespace(command="mine", tasks=tasks, out=self.root, max_tests=1, per_task=30,
                                  max_solutions=100, retries=0)
        settings = {"image": "fixture-image"}
        with judge.run_dir(args, settings) as (root, checksum), patch("judge.mine_solution", observations):
            summary = judge.mine(args, root, settings, checksum)
            judge.save_json(root / "summary.json", summary)

    def prepare(self, name="prepared"):
        return prep.prepare(self.root, self.tokenizer, self.base, self.work / name)

    def test_blind_cohort_and_split_precedence(self):
        manifest = self.prepare()
        output = self.work / "prepared"
        self.assertEqual(manifest["included"], {"test": 1, "validation": 1, "train": 1})
        self.assertEqual(manifest["split_problem_ids"], {"train": ["1553A"], "validation": ["1560C"], "test": ["1560A"]})
        train, = judge.records(output / "train.jsonl")
        validation, = judge.records(output / "validation.jsonl")
        prompt, = judge.records(output / "test_prompts.jsonl")
        scoring, = judge.records(output / "test_pairs.jsonl")
        self.assertEqual(train["messages"][-1], {"role": "assistant", "content": "1\n9\n"})
        self.assertEqual(validation["messages"][-1], train["messages"][-1])
        self.assertEqual([msg["role"] for msg in prompt["messages"]], ["system", "user"])
        self.assertEqual(prompt["pair_id"], scoring["pair_id"])
        self.assertEqual(set(prompt), {"pair_id", "problem_id", "split", "messages"})
        self.assertTrue({"stdin", "expected", "stdout", "evidence"}.isdisjoint(scoring))
        for hidden in ("987654321", "99\n", "17\n", "observations/"):
            self.assertNotIn(hidden, prompt["messages"][1]["content"])
        excluded, = judge.records(output / "exclusions.jsonl")
        self.assertEqual(excluded["reason"], "duplicate_source_in_test")
        self.assertEqual(self.prepare("second"), manifest)

    def test_corrupted_observation_fails_without_partial_output(self):
        pair = next(judge.records(self.root / "pairs.jsonl"))
        path = self.root / pair["evidence"]
        evidence = prep.load_json(path)
        evidence["additional"][0]["metrics"]["exit_code"] = 1
        judge.save_json(path, evidence)
        with self.assertRaisesRegex(ValueError, "Missing completed wrong_answer"):
            self.prepare()
        self.assertFalse((self.work / "prepared").exists())

    def test_mismatching_pair_labels_and_missing_summary(self):
        pairs = self.root / "pairs.jsonl"
        rows = list(judge.records(pairs))
        rows[0]["stdin"] = "1\n8\n"
        with pairs.open("w") as file:
            for row in rows:
                judge.write_line(file, row)
        with self.assertRaisesRegex(ValueError, "wrong-answer witness"):
            self.prepare()
        (self.root / "summary.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()

    def test_huggingface_entrypoint_uses_pinned_tokenizer_without_mlx(self):
        transformers = Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = self.tokenizer
        argv = ["prepare_pairs.py", "--mined-dir", str(self.root), "--hf-tokenizer",
                "--out", str(self.work / "colab")]
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"transformers": transformers, "mlx_lm": None}):
            with contextlib.redirect_stdout(io.StringIO()):
                prep.main()
        base = prep.CONFIG["base"]
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            base["repo"], revision=base["revision"], trust_remote_code=False)
        self.assertEqual(prep.load_json(self.work / "colab" / "manifest.json")["base"]["revision"], base["revision"])

    def test_exact_generation_and_supervision_boundaries(self):
        pair = next(judge.records(self.root / "pairs.jsonl"))
        pair["split"] = "test"
        prompt = prep.encode_pair(pair, self.tokenizer)[0]["messages"]
        n = len(prep.prompt_tokens(self.tokenizer, prompt))
        with patch.dict(prep.CONFIG, {"context": n + 4, "generation": {"max_tokens": 4}}):
            self.assertIsNotNone(prep.encode_pair(pair, self.tokenizer)[0])
            self.assertEqual(prep.encode_pair(dict(pair, statement=pair["statement"] + "x"), self.tokenizer)[1],
                             "prompt_exceeds_generation_context")
            pair.update(split="validation", stdin="a\nb")
            self.assertIsNotNone(prep.encode_pair(pair, self.tokenizer)[0])
            pair["stdin"] += "\n"
            self.assertEqual(prep.encode_pair(pair, self.tokenizer)[1], "training_sequence_exceeds_context")
        with patch.dict(prep.CONFIG, {"context": n + 10, "generation": {"max_tokens": 4}}):
            self.assertIsNotNone(prep.encode_pair(pair, self.tokenizer)[0])
            pair["stdin"] += "a"
            self.assertEqual(prep.encode_pair(pair, self.tokenizer)[1], "target_exceeds_generation_budget")


if __name__ == "__main__":
    unittest.main()
