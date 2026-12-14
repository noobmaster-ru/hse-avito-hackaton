"""Synthetic tests only. No submitted program is executed here."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
from contracts import oracle, same, InvalidInput  # noqa: E402


class OracleTests(unittest.TestCase):
    def test_examples(self):
        for problem, text, answer in [
            ("879_A", "3\n1 2\n1 2\n1 2\n", "5"),
            ("131_A", "a", "A"),
            ("66_B", "5\n1 2 3 2 1", "5"),
            ("1545_A", "2\n3\n3 2 1\n3\n1 3 2", "YES\nNO"),
            ("349_A", "3\n25 50 100", "NO"),
            ("1454_B", "2\n3\n2 1 1\n2\n2 2", "1\n-1"),
            ("1462_A", "1\n4\n1 3 4 2", "1 2 3 4"),
            ("873_B", "5\n01011", "4"),
            ("938_A", "6\naayegh", "agh"),
            ("144_A", "4\n1 1 2 2", "3"),
            ("1469_A", "3\n()\n)?(?\n(??)", "YES\nNO\nYES"),
            ("1020_B", "3\n2 3 2", "2 2 3"),
            ("26_B", ")(()()(", "4"),
            ("534_B", "3 3\n4 1", "14"),
        ]:
            with self.subTest(problem=problem):
                self.assertEqual(oracle(problem, text), answer)
        self.assertTrue(same("980_A", "yEs\n", "YES"))
        self.assertFalse(same("131_A", "abc", "ABC"))

    def test_malformed(self):
        for problem, text in [
            ("131_A", "a\n\n"),
            ("732_A", "0 1"),
            ("349_A", "2\n20 100"),
            ("227_B", "2\n1 1\n1\n1"),
            ("1535_A", "1\n3 3 1 2"),
            ("1020_B", "1\n2"),
            ("1469_A", "1\n(())"),
            ("534_B", "3 10\n2 1"),
        ]:
            with self.assertRaises(InvalidInput):
                oracle(problem, text)


try:
    import torch
    import train_depth as train
    import portable as m
    from fit import answer_hidden, create
except ModuleNotFoundError as e:
    if e.name not in {"torch", "safetensors", "tokenizers"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the training dependencies")
class DepthTraining(unittest.TestCase):
    def test_three_block_gradients(self):
        torch.manual_seed(80)
        w = {k + ".weight": torch.ones(m.D) for k in ("input_layernorm", "post_attention_layernorm")}
        for key, d in zip("qkvo", [2048, 256, 256, 2048]):
            w[f"self_attn.{key}_proj.weight"] = torch.randn(d, m.D) * 0.01
        for key in ["up", "gate"]:
            w[f"mlp.{key}_proj.weight"] = torch.randn(32, m.D) * 0.01
        w["mlp.down_proj.weight"] = torch.randn(m.D, 32) * 0.01
        adapters = {k: create(w, 8, 16, "qkvo") for k in (33, 34, 35)}
        variables = train.tensors(adapters)
        self.assertEqual(sum(p.numel() for p in variables), 307200)
        with torch.no_grad():
            for layer in adapters.values():
                for _, b, _ in layer.values():
                    b.normal_(0, 0.01)
        samples = [(torch.randn(n, m.D), [1, 2]) for n in (5, 8)]
        fast = answer_hidden(w, adapters[35], train.preceding(samples, {33: w, 34: w}, adapters))
        control = []
        for x, _ in samples:
            f = m.frequencies(torch.arange(len(x)))
            hidden = x[None]
            for i in [33, 34, 35]:
                hidden = m.full(hidden, w, f, adapters[i])[0]
            control.append(hidden[0, -2:])
        slow = torch.cat(control)
        torch.testing.assert_close(fast, slow, atol=2e-5, rtol=3e-5)
        vector = torch.randn_like(fast) / 10
        gx = torch.autograd.grad((fast * vector).sum(), variables)
        gy = torch.autograd.grad((slow * vector).sum(), variables)
        for actual, expected in zip(gx, gy, strict=True):
            self.assertGreater(float(actual.norm()), 0.0)
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=5e-4)
        with tempfile.TemporaryDirectory() as d:
            train.export(adapters, Path(d), "three", 32)
            loaded = m.load_adapter(Path(d))
            for i in adapters:
                for key in loaded[i]:
                    torch.testing.assert_close(loaded[i][key][1], adapters[i][key][1])

    def test_resume_adamw(self):
        variables = [torch.randn(8, requires_grad=True)]
        opt = torch.optim.AdamW(variables, lr=train.LR, weight_decay=0)

        def advance(x, o):
            o.zero_grad()
            x.square().sum().backward()
            o.step()

        advance(variables[0], opt)
        with tempfile.TemporaryDirectory() as d:
            train.backup(Path(d), variables, opt, {"signature": "unit", "history": [1]})
            copy = [torch.zeros(8, requires_grad=True)]
            other = torch.optim.AdamW(copy, lr=train.LR, weight_decay=0)
            train.reload_progress(Path(d) / "progress.safetensors", copy, other, "unit")
            advance(variables[0], opt)
            advance(copy[0], other)
            self.assertTrue(torch.equal(variables[0], copy[0]))


if __name__ == "__main__":
    unittest.main()
