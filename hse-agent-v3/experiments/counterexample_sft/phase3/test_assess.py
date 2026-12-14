"""Synthetic tests of paired sampling, transport and scoring. No participant code."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import assess as a
import depth_metrics as stats


def sample(key, arm, n):
    raw = ["a", "a\n", "a\nb", "ABC", "X"][n - 1]
    return dict(model=arm, pair_id=key, attempt=n, seed=a.attempt_seed(key, n), stdin=raw, eos=True, tokens=2)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.code = "f" * 64
        self.key = "cf-new/131_A/" + self.code
        self.prompts = [dict(pair_id=self.key, task="131_A")]
        self.samples = {arm: [sample(self.key, arm, i) for i in range(5, 0, -1)] for arm in a.ARMS}
        self.meta = {"torch": "unit"}
        self.data = dict(meta=self.meta, samples=self.samples)

    def test_alignment(self):
        ordered = a.validate(self.prompts, self.data, self.meta)
        self.assertEqual([r["attempt"] for r in ordered[0]], list(range(1, 6)) * len(a.ARMS))
        self.samples["three"][0]["seed"] += 1
        with self.assertRaises(ValueError):
            a.validate(self.prompts, self.data, self.meta)
        self.samples["three"].pop()
        with self.assertRaises(ValueError):
            a.validate(self.prompts, self.data, self.meta)

    def test_transport(self):
        with patch.object(a, "protocol", return_value=self.meta):
            manifest, packet, _ = a.pack(self.prompts, self.data)
        event = a.event(packet)
        self.assertEqual(a.unpack(event, manifest, 1), packet)
        with self.assertRaises(ValueError):
            a.unpack(event, manifest, 2)
        with self.assertRaises(ValueError):
            a.unpack(event, dict(manifest, packet_sha256="changed"), 1)
        with self.assertRaises(ValueError):
            a.unpack(dict(event, action="other"), manifest, 1)
        event["client_payload"]["data"] += "AAAA"
        with self.assertRaises(ValueError):
            a.unpack(event, manifest, 1)

    def test_full_join(self):
        tasks = {"131_A": {"tests": [[0, "a", "A"]]}}
        evidence = dict(tasks=[dict(task="131_A", selected=[dict(code_sha256=self.code)])])
        self.meta["holdout"] = dict(tasks=1, programs=1, evidence_sha256=a.fingerprint(evidence))
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(a, "protocol", return_value=self.meta),
            patch.object(stats, "protocol", return_value=self.meta),
        ):
            root = Path(d)
            manifest, packet, _ = a.pack(self.prompts, self.data)
            results = []
            for j, text in enumerate(packet[0]):
                result = dict(stdin_sha256=a.sha(text), verdict="invalid_input")
                if j % 5 != 2:
                    expected = a.oracle("131_A", text)
                    mismatch = j == len(packet[0]) - 1
                    result.update(
                        expected_sha256=a.sha(expected),
                        stdout_sha256=a.sha("bad" if mismatch else expected),
                        exit_code=0,
                        signal=None,
                        stdout_truncated=False,
                        verdict="wrong_answer" if mismatch else "match",
                    )
                results.append(result)
            observations = dict(
                manifest_sha256=a.fingerprint(manifest),
                observations=[dict(pair_id=self.key, results=results)],
            )
            file = root / "generations.json"
            a.save(file, manifest)
            a.save(root / "qualification.json", evidence)
            ledger = root / "attempts.csv"
            with (
                patch.object(a, "MANIFEST", file),
                patch.object(stats, "ROOT", root),
                patch.object(stats, "MANIFEST", file),
                patch.object(stats, "LEDGER", ledger),
            ):
                a.join(tasks, self.prompts, self.data, observations, ledger)
                pairs = stats.load()
                s = stats.summarize(pairs, "three")
                self.assertEqual(s["cumulative"], [0, 0, 0, 0, 1])
                self.assertEqual((s["duplicate"], s["qualification_inputs"], s["valid"]), (1, 2, 4))
                self.assertEqual(stats.summarize(pairs, "one")["at5"], 0)
                bad = results[-1]
                bad["exit_code"] = 1
                with self.assertRaises(ValueError):
                    a.join(tasks, self.prompts, self.data, observations, ledger)
                with ledger.open() as f:
                    rows = list(csv.DictReader(f))
                rows[-1]["stdout_truncated"] = "True"
                with self.assertRaises(ValueError):
                    stats.verify_row(rows[-1], set())

    def test_switch_uses_original_attempt_positions(self):
        def row(index):
            return dict(
                verdict="wrong_answer" if index == 2 else "match",
                eos="False",
                qualification_input="0",
                extra_cases="0",
            )

        pair = dict(arms={"one": [row(i) for i in range(5)], "three": [row(-1) for _ in range(5)]})
        results = stats.switches([pair], "three", "one")
        self.assertEqual([x["at5"] for x in results], [1, 1, 1, 0, 0, 0])
        self.assertFalse(any(x["strict"] for x in results))

    def test_paired_clusters(self):
        def pair(task, success):
            return dict(
                task=task,
                arms={
                    arm: [dict(verdict="wrong_answer" if arm == success else "match")]
                    for arm in ["one", "three"]
                },
            )

        pairs = [pair("x", "one"), pair("x", "one"), pair("y", "three")]
        comparison = stats.contrast(pairs, "three", "one")
        self.assertEqual(comparison["delta_pp"], -33.33)
        self.assertEqual(comparison["paired_task_ci95_pp"], [-100, 100])
        self.assertEqual(comparison["wins"], 1)
        self.assertEqual(comparison["losses"], 2)


try:
    import torch
    from generate_depth import Checkpoint
    import paired_decode as pd
except ModuleNotFoundError as e:
    if e.name not in {"torch", "tokenizers", "safetensors"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the training dependencies")
class DecoderTests(unittest.TestCase):
    def test_restore_branches(self):
        slots = []
        fresh = []
        for ids in ([1, 2, 3], [3, pd.EOS], [5, 6], [8] * 256):
            kv = {
                k: torch.full((len(ids) - 1, 2, 2, 3), float(ids[0] + k), dtype=torch.bfloat16)
                for k in range(pd.DEPTH)
            }
            slots.append(dict(ids=ids, past=kv))
            fresh.append(dict(ids=[ids[0]], past={}))
        with tempfile.TemporaryDirectory() as d:
            ck = Checkpoint(Path(d), {"meta": 1})
            ck.save(slots, 10)
            self.assertEqual(ck.restore(fresh), 10)
            with self.assertRaises(ValueError):
                Checkpoint(Path(d), {"meta": 2}).restore(fresh)
        for i in range(len(slots)):
            self.assertEqual(fresh[i]["ids"], slots[i]["ids"])
            if i in (0, 2):
                for k, v in slots[i]["past"].items():
                    self.assertTrue(torch.equal(fresh[i]["past"][k], v))
            else:
                self.assertFalse(fresh[i]["past"])

    def test_base_missing_adapter(self):
        # The base is deliberately absent in the adapter map. The two outputs
        # must agree for a shared prefix if neither branch has an update here.
        class Model:
            @staticmethod
            def block(_):
                return {}

        def qkv(x, w, freq, adapter):
            return x.view(1, 16, 128), x[:, :256].view(1, 2, 128), x[:, :256].view(1, 2, 128)

        x = torch.randn(1, 2048)
        kv = torch.randn(2, 2, 2, 128).bfloat16()
        xs = [
            dict(arm=k, hidden=x, freq=None, items=[(dict(past={}), slice(0, 1), slice(0, 2))])
            for k in ["base", "one"]
        ]
        with patch.object(pd, "qkv", qkv), patch.object(pd, "residual", lambda x, w, y, a: y):
            pd.token_batch(Model(), xs, 0, {"base": [kv], "one": [kv]}, {"one": {}})
        self.assertTrue(torch.equal(xs[0]["hidden"], xs[1]["hidden"]))


if __name__ == "__main__":
    unittest.main()
