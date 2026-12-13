"""Offline checks for the external baseline, input pinning, and the shared scorer."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hosted_judge as hj
import openrouter_eval as api
import report
from model_io import fingerprint


class CoderNextTests(unittest.TestCase):
    def test_same_prompt_and_budget_no_tools(self):
        def fake_prompts(path):
            n = 48 if path.parent.name == "atcoder" else 27
            return [
                {
                    "pair_id": f"{path.parent.name}/{i}",
                    "messages": [
                        {"role": "system", "content": "test"},
                        {"role": "user", "content": "statement and source"},
                    ],
                }
                for i in range(n)
            ]

        lock = hj.read(hj.STUDY / "frozen.json")["evaluation_files"]
        with (
            patch.object(api.judge, "file_digest", side_effect=lambda p: lock[p.parent.name + "/" + p.name]),
            patch.object(api.bs, "read_pairs"),
            patch.object(api, "read_rows", side_effect=fake_prompts),
        ):
            jobs, meta = api.plan(Path("mock"))
        self.assertEqual(len(jobs), 375)
        self.assertEqual(len({(s["pair_id"], s["attempt"]) for _, s, _ in jobs}), 375)
        for ds, slot, body in jobs:
            self.assertEqual(slot["seed"], api.attempt_seed(slot["pair_id"], slot["attempt"]))
            self.assertEqual(meta[ds]["protocol_sha256"], fingerprint(meta[ds]["protocol"]))
            self.assertNotIn("tools", body)
            self.assertEqual(body["messages"][1]["content"], "statement and source")
            self.assertEqual((body["temperature"], body["top_p"], body["max_tokens"]), (0.7, 0.95, 256))

    def test_no_trimming_or_silent_model_fallback(self):
        body = {"messages": [{"content": "x"}], "max_tokens": 256, "provider": api.ROUTE}
        obj = {
            "model": api.MODEL,
            "provider": "Parasail",
            "choices": [{"finish_reason": "stop", "message": {"content": " 1\n\n"}}],
            "usage": {"cost": 0.00001, "prompt_tokens": 10, "completion_tokens": 3},
        }
        self.assertEqual(api.parse_response(obj, body)["stdin"], " 1\n\n")
        for changed in (
            {"model": "other"},
            {"provider": "other"},
            {"choices": []},
            {"usage": dict(obj["usage"], cost=2)},
        ):
            with self.assertRaises(ValueError):
                api.parse_response({**obj, **changed}, body)

    def test_restarting_does_not_reset_reservations(self):
        body = {"messages": [{"content": "x"}], "max_tokens": 256, "provider": api.ROUTE}
        with tempfile.TemporaryDirectory() as work:
            ledger = Path(work) / "requests.jsonl"
            limit = api.reserve(body)
            api.Budget(ledger, limit).charge({"attempt": 1}, body)
            with self.assertRaisesRegex(ValueError, "exhausted"):
                api.Budget(ledger, limit).charge({"attempt": 2}, body)
            self.assertEqual(len(ledger.read_text().splitlines()), 1)

    def test_standalone_success_uses_first_five_and_normal_wrong_answer(self):
        pair = {"pair_id": "p", "problem_id": "t", "split": "test"}
        values = ["invalid_input", "runtime_error", "match", "wrong_answer", "time_limit"]
        rows = [
            dict(
                pair,
                attempt=i,
                model="coder_next",
                seed=i,
                stdin="x",
                valid=v != "invalid_input",
                protocol_sha256="0" * 64,
                judge_sha256="1" * 64,
                verdict=v,
            )
            for i, v in enumerate(values, 1)
        ]
        summary, _, pending = report.summarize([pair], {"coder_next": rows})
        self.assertFalse(pending)
        m = summary["arms"]["coder_next"]["metrics"]
        self.assertEqual([m[k]["numerator"] for k in report.METRICS], [0, 1, 4])
        self.assertIn("Coder Next", report.markdown(summary))
        self.assertTrue(report.summarize([pair], {"coder_next": rows[:-1]})[2])

    def test_remote_packet_cannot_change_public_sources_or_messages(self):
        data = {n: "mock" for n in hj.filenames(hj.NEXT_ARMS)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, prefix in [("frozen.json", False), ("frozen_next.json", True)]:
                digests = {
                    k: hj.digest(v.encode()) for k, v in data.items() if k.startswith("samples/") == prefix
                }
                (root / name).write_text(json.dumps({"evaluation_files": digests}))
            with patch.object(hj, "STUDY", root):
                pkt = hj.pack(data)
                packet = root / "event"
                packet.write_text(json.dumps(pkt))
                self.assertEqual(hj.unpack(packet, root / "unpacked"), hj.NEXT_ARMS)
                for name in data:
                    with self.assertRaises(ValueError):
                        hj.pack({**data, name: "changed"})


if __name__ == "__main__":
    unittest.main()
