"""Offline checks for response labels, adapter identity and resumable sampling."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cuda_run as run


class CudaRunTests(unittest.TestCase):
    def test_code_ablation_hides_only_source_and_does_not_change_frozen_prompt(self):
        messages = [{"role": "system", "content": "Generate one test."},
                    {"role": "user", "content": "Problem statement:\nExample\n\nProposed Python solution:\nprint(7)"}]
        row = {"pair_id": "id", "problem_id": "CF-2031A", "messages": messages}
        hidden = run.generation_messages(row, True)
        self.assertEqual(hidden, [messages[0], {"role": "user", "content": "Problem statement:\nExample"}])
        self.assertIn("print(7)", run.generation_messages(row, False)[1]["content"])
        with self.assertRaisesRegex(ValueError, "boundary"):
            run.generation_messages({**row, "messages": hidden}, True)
        with self.assertRaisesRegex(ValueError, "Codeforces"):
            run.generation_messages({**row, "problem_id": "atcoder/abc"}, True)

    def test_role_split_and_target_token_checks(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "rows.jsonl"
            row = {"pair_id": "a", "problem_id": "17A", "split": "train", "messages": ["example"]}
            path.write_text(json.dumps(row) + "\n")
            with patch.object(run, "training_tokens", return_value=([10, 11, 12, 13], 2)):
                self.assertEqual(run.read_split(path, "train", object()), ([("a", [10, 11, 12, 13], 2)], {"17A"}))
                with self.assertRaisesRegex(ValueError, "validation"):
                    run.read_split(path, "validation", object())
            with patch.object(run, "training_tokens", return_value=(list(range(2050)), 2045)):
                with self.assertRaisesRegex(ValueError, "context"):
                    run.read_split(path, "train", object())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_causal_response_loss_and_gradient_match_masked_cross_entropy(self):
        import torch
        torch.manual_seed(7)

        class TinyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transitions = torch.nn.Parameter(torch.randn(9, 9))

            def forward(self, input_ids, logits_to_keep, use_cache):
                return SimpleNamespace(logits=self.transitions[input_ids[:, -logits_to_keep:]])

        model = TinyLM()
        ids = [2, 1, 4, 3, 5]
        actual = run.loss_for(model, "cpu", ("synthetic", ids, 3))
        gradient, = torch.autograd.grad(actual, model.parameters())
        reference = torch.nn.functional.cross_entropy(model.transitions[ids[:-1]],
                                                      torch.tensor([-100, -100, 3, 5]))
        expected_gradient, = torch.autograd.grad(reference, model.parameters())
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(gradient, expected_gradient)

    def test_adapter_config_is_pinned_and_smoke_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "adapter_config.json").write_text("{}")
            (path / "adapter_model.safetensors").write_bytes(b"fixture")
            selection = {"base": {"backend": "test"}, "mode": "smoke", "complete": True,
                         "adapter_sha256": run.adapter_hash(path)}
            run.save_json(path / "selection.json", selection)
            with self.assertRaisesRegex(ValueError, "Adapter"):
                run.check_selection(path, selection["base"])
            selection["mode"] = "main"
            run.save_json(path / "selection.json", selection)
            self.assertEqual(run.check_selection(path, selection["base"]), selection)
            (path / "adapter_config.json").write_text('{"r": 64}')
            with self.assertRaisesRegex(ValueError, "Adapter"):
                run.check_selection(path, selection["base"])

    def test_drive_cache_survives_runtime_reset_and_isolates_weights(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            cache = path / "drive"
            meta = {"model": "base", "protocol_sha256": "f" * 64}
            prompts = [("a", [1])]
            first = path / "runtime1" / "base.jsonl"
            second = path / "runtime2" / "base.jsonl"
            run.collect(first, meta, prompts, lambda *args: "1\n", cache)
            run.collect(second, meta, prompts, lambda *args: self.fail("cached pair regenerated"), cache)
            self.assertEqual(second.read_bytes(), first.read_bytes())
            adapter = path / "runtime2" / "adapter.jsonl"
            run.collect(adapter, {**meta, "model": "adapter"}, prompts, lambda *args: "2\n", cache)
            self.assertEqual([json.loads(r)["stdin"] for r in adapter.read_text().splitlines()], ["2\n"] * 5)

    def test_resume_only_missing_pairs_preserves_raw_output(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "base.jsonl"
            meta = {"model": "base", "protocol_sha256": "f" * 64}
            prompts = [("a", [1]), ("b", [2])]
            calls = []
            def interrupt(ids, seed):
                if ids == [2]:
                    raise KeyboardInterrupt
                calls.append(seed)
                return " 1\n"
            with self.assertRaises(KeyboardInterrupt):
                run.collect(out, meta, prompts, interrupt)
            self.assertEqual(len(calls), 5)
            self.assertFalse(out.exists())

            def finish(ids, seed):
                self.assertEqual(ids, [2])
                return "2\n"

            run.collect(out, meta, prompts, finish)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual([r["stdin"] for r in rows], [" 1\n"] * 5 + ["2\n"] * 5)
            self.assertEqual([r["seed"] for r in rows[:5]], [run.attempt_seed("a", i) for i in range(1, 6)])
            run.collect(out, meta, prompts, lambda *args: self.fail("completed pair regenerated"))
            with self.assertRaisesRegex(ValueError, "different"):
                run.collect(out, {**meta, "model": "adapter"}, prompts, finish)


if __name__ == "__main__":
    unittest.main()
