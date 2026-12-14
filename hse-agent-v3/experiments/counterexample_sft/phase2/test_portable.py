"""Independent synthetic checks for prefix isolation, incremental decoding, and training."""

import unittest
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent))
from rewards import domain, SIZES
from replay import revise, SEP
from evaluate import unpack, EVENT
import base64
import lzma


class TestStudy(unittest.TestCase):
    def test_examples(self):
        for ds, marker in (("atcoder", "EXAMPLES:"), ("codeforces", "Examples:")):
            s = "io\n" + marker + "\nknown input" + SEP + "print('Examples:')"
            out = revise([{"role": "system", "content": "old"}, {"role": "user", "content": s}], ds)
            self.assertEqual(out[1]["content"], "io" + SEP + "print('Examples:')")
            self.assertEqual("first line must be 1" in out[0]["content"], ds == "codeforces")
            with self.assertRaises(ValueError):
                revise(out, ds)

    def test_domain(self):
        for i, n in SIZES.items():
            self.assertEqual(len(domain(i)), n)
        self.assertEqual(domain(44)["3 4"], "1")
        self.assertEqual(domain(44)["2 4"], "6")
        self.assertEqual(domain(87)["60"], str(2**30))
        self.assertEqual(domain(4)["xoo"], "900")
        self.assertEqual(domain(6)["G"], "C")

    def test_reject_unapproved(self):
        data = base64.b64encode(lzma.compress(json.dumps({"atcoder": "bad"}).encode())).decode()
        with self.assertRaises(ValueError):
            unpack({"event_type": EVENT, "client_payload": {"data": data}}, {})


try:
    import torch
    import features as feat
    import portable as m
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Install the portable training dependencies")
class TestCPU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        # Full head dimensions and narrow FFN. These are random test weights only.
        w = {k + ".weight": torch.ones(m.D) for k in ("input_layernorm", "post_attention_layernorm")}
        for key, d in zip("qkvo", [m.D, 256, 256, m.D]):
            w[f"self_attn.{key}_proj.weight"] = torch.randn(d, m.D) * 0.01
        for key in ["up", "gate"]:
            w[f"mlp.{key}_proj.weight"] = torch.randn(32, m.D) * 0.01
        w["mlp.down_proj.weight"] = torch.randn(m.D, 32) * 0.01
        self.w = w

    def test_no_tree_leakage(self):
        batch = [
            dict(task=1, role="train", program=j, case=i, prefix=pre, y=y)
            for i, (j, pre, y) in enumerate(
                [(0, [1, 2, 3, 4], [5, 6]), (1, [1, 2, 7], [8]), (0, [1, 2, 3, 4], [9, 10, 11])]
            )
        ]
        p = feat.layout(batch)
        x = torch.randn(len(p["ids"]), m.D)
        actual = feat.tree(x, self.w, p, m.frequencies(p["positions"]))
        for rec in p["examples"]:
            idx = rec["path"]
            r = batch[rec["case"]]
            self.assertEqual(p["ids"][idx].tolist(), r["prefix"] + r["y"])
            ref = m.full(x[idx][None], self.w, m.frequencies(torch.arange(len(idx))))[0][0]
            torch.testing.assert_close(actual[idx], ref, rtol=2e-5, atol=2e-5)

    def test_prompt_and_decode(self):
        class Mock:
            pass

        core = Mock()
        core.emb = torch.randn(60, m.D)
        core.block = lambda _: self.w
        core.logits = lambda x: x
        lengths = torch.tensor([2, 4])
        ids = [[1, 2], [5, 6, 7, 8]]
        kv = []
        for prompt in ids:
            _, k, v = m.full(core.emb[prompt][None], self.w, m.frequencies(torch.arange(len(prompt))))
            kv.append(torch.stack([k[0], v[0]], dim=1).bfloat16())
        from unittest.mock import patch

        with patch.object(m, "DEPTH", 1):
            tail = [None]
            for t, parents, previous, tokens, all_ids in [
                (0, [0, 0, 1], [0, 1, 2], [11, 12, 13], [[1, 2, 11], [1, 2, 12], [5, 6, 7, 8, 13]]),
                (1, [0, 1], [1, 2], [15, 16], [[1, 2, 12, 15], [5, 6, 7, 8, 13, 16]]),
            ]:
                y = m.step(
                    core,
                    torch.tensor(tokens),
                    torch.tensor(parents),
                    lengths,
                    [torch.cat(kv)],
                    tail,
                    t,
                    torch.tensor(previous),
                    {},
                )
                for j, prompt in enumerate(all_ids):
                    x = core.emb[prompt]
                    q, k, v = m.qkv(x, self.w, m.frequencies(torch.arange(len(x))))
                    ref = m.residual(x, self.w, feat.attend(q, k.bfloat16().float(), v.bfloat16().float()))
                    torch.testing.assert_close(y[j], ref[-1], rtol=3e-5, atol=3e-5)

    def test_response_only_training(self):
        import fit

        adapter = fit.create(self.w, 8, 16, "qkvo")
        data = [(torch.randn(n, m.D), list(range(k))) for n, k in [(10, 4), (12, 5)]]
        for a, b, _ in adapter.values():
            with torch.no_grad():
                b.normal_(std=0.002)
        out = fit.answer_hidden(self.w, adapter, data)
        expected = torch.cat(
            [
                m.full(x[None], self.w, m.frequencies(torch.arange(len(x))), adapter)[0][0, -len(y) :]
                for x, y in data
            ]
        )
        torch.testing.assert_close(out, expected, rtol=3e-5, atol=3e-5)
        grads = torch.autograd.grad(out.square().mean(), fit.params(adapter))
        control = torch.autograd.grad(expected.square().mean(), fit.params(adapter))
        for g, ref in zip(grads, control):
            torch.testing.assert_close(g, ref, rtol=1e-4, atol=1e-6)
            self.assertTrue(g.abs().sum() > 0)
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fit.export(adapter, root, "Unit test")
            loaded = m.load_adapter(root)[35]
            torch.testing.assert_close(fit.answer_hidden(self.w, loaded, data), out)

    def test_group_policy(self):
        import grpo

        self.assertTrue(torch.equal(grpo.advantages([1, 1]), torch.zeros(2)))
        adv = grpo.advantages([-1, 1])
        new = torch.tensor([-2.0, -2.0], requires_grad=True)
        old = new.detach()
        loss, kl, clip = grpo.loss_terms(new, old, adv)
        loss.mean().backward()
        self.assertLess(float(new.grad[1]), 0.0)
        self.assertGreater(float(new.grad[0]), 0.0)
        self.assertEqual(kl.tolist(), [0.0, 0.0])
        self.assertEqual(clip.tolist(), [0.0, 0.0])
        _, kl, clip = grpo.loss_terms(new.detach() + torch.tensor([-0.5, 0.5]), old, adv)
        self.assertTrue((kl > 0).all())
        self.assertEqual(clip.tolist(), [1.0, 1.0])
        for x, y in [("A", 1), ("A\n", 1), ("B", 0), ("A\n\n", -1), (" A", -1)]:
            self.assertEqual(grpo.reward(x, {"A": 1, "B": 0}), y)

    def test_speculative(self):
        import paired_decode as p
        from tests.test_student import VARIANT, STATEMENT
        from harness.student import direct_messages
        from replay import SYSTEM

        self.assertEqual(direct_messages(STATEMENT.decode(), VARIANT)[0]["content"], SYSTEM)
        self.assertEqual(p.accept([1, 2, 1], [1, 2, 3, 4]), [1, 2, 3])
        self.assertEqual(p.accept([1, 2, 1], [1, 2, 1, 3]), [1, 2, 1, 3])
        self.assertEqual(p.speculate([3, 5] * 4)[:4], [3, 5, 3, 5])
        self.assertEqual(p.speculate([1] * 255), [])
        for length in (1, 4, 13):
            q = torch.randn(length, m.H, m.HD)
            kv = torch.randn(11 + length, 2, m.G, m.HD)
            result = p.branch(q, kv)
            control = torch.cat(
                [
                    feat.attend(
                        q[j : j + 1],
                        kv[: 12 + j, 0],
                        kv[: 12 + j, 1],
                        torch.ones(1, 12 + j, dtype=torch.bool),
                    )
                    for j in range(length)
                ]
            )
            torch.testing.assert_close(result, control, rtol=3e-5, atol=2e-5)

    def test_nucleus(self):
        logits = torch.randn(17, 3000)
        q = torch.rand(17)
        v, ind = (logits / 0.7).softmax(-1).sort(descending=True)
        cdf = v.cumsum(-1)
        ends = (cdf < 0.95).sum(-1, keepdim=True)
        idx = (cdf <= (q[:, None] * cdf.gather(1, ends))).sum(-1)
        self.assertEqual(m.draw(logits, q).tolist(), ind[torch.arange(17), idx].tolist())


if __name__ == "__main__":
    unittest.main()
