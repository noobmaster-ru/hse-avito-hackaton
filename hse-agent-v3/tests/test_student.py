"""Synthetic tests for the optional single-model student route."""

from pathlib import Path
import tempfile
from hashlib import sha256
import re
import time
import json
import os
import unittest
from unittest.mock import patch

from harness.agent import run_agent
from harness.dataset import TaskSet
from harness.engine import ExperimentEngine
from harness.generated import ExperimentTools, GeneratedContract
from harness.runtime.artifacts import Artifacts
from harness.runtime.config import configuration, ROOT
from harness.runtime.openrouter import Reply
from harness.runtime.providers import select_transport
from harness.runtime.trace import Trace
from harness.student import LocalStudent, direct_messages
from harness.tools.experiments import experiment_tools
from tests.test_harness_agent import Engine, QueueProvider, call, answer
from tests.fixtures.semantic_cli import STATEMENT, scripted_provider

VARIANT = "s = input()\nprint(int('x' in s))\n"
NAME = "letters-variant"


def raw(text, reason="stop"):
    return Reply(
        text=text,
        usage={},
        finish_reason=reason,
        envelope={
            "model": LocalStudent.model,
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": reason}],
        },
    )


class Directed(Engine):
    stage = "TARGET"
    targets_after_screen = [NAME]
    context = {"statement": STATEMENT.decode()}
    tools = experiment_tools(
        [],
        [NAME],
        stage="TARGET",
        registered=True,
        shared_remaining=False,
        directed_targets=targets_after_screen,
        reducible={},
        observations={},
        generator_slots=False,
    )

    def dispatch(self, name, args):
        self.calls.append((name, args))
        if name == "read_submission":
            return {"target": NAME, "language": "py", "source": VARIANT}
        self.complete = True
        return {"tested": 1}


class TestStudent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = configuration(ROOT / "tests/fixtures/fast.json", harness=True, llm="local-qwen3b")
        self.opts = {**self.cfg["model"], "request_interval_seconds": 0}

    def simulate(self, budget=2, reason="stop"):
        engine = Directed(self.root)
        provider = QueueProvider(
            answer(call("source", "read_submission", {"target": NAME})), raw("xx\n", reason)
        )
        stats = run_agent(engine, max_calls=budget, provider=provider, model_config=self.opts)
        return engine, provider, stats

    def test_request_after_read(self):
        eng, provider, stats = self.simulate()
        self.assertEqual((stats["tool_calls"], stats["adapter_proposals"], stats["llm_calls"]), (1, 1, 2))
        self.assertEqual([r["model"] for r in provider.requests], [LocalStudent.model] * 2)
        self.assertEqual(provider.requests[0]["tool_choice"], "required")
        self.assertNotIn("tools", provider.requests[1])
        self.assertNotIn("tool_choice", provider.requests[1])
        self.assertEqual(provider.requests[1]["messages"], direct_messages(STATEMENT.decode(), VARIANT))
        self.assertEqual(eng.calls[-1], ("run_family", dict(family="explicit", target=NAME, inputs=["xx\n"])))
        data = json.loads((self.root / "agent/calls/002/proposal.json").read_bytes())
        self.assertEqual(data["read_tool_id"], "source")

    def test_no_extra_call(self):
        eng, p, stats = self.simulate(1)
        self.assertEqual(len(p.requests), 1)
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(stats["adapter_proposals"], 0)

    def test_no_truncated_proposal(self):
        eng, p, stats = self.simulate(reason="length")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(stats["protocol_errors"], 1)

    def test_loopback_only(self):
        route = select_transport(self.opts)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(route.load_key(), "local")
            conn = route.connect()
            self.assertEqual((conn.host, conn.port), ("127.0.0.1", 8000))
            conn.close()

    @unittest.skipUnless(os.getenv("V3_DOCKER_TESTS") == "1", "requires a Linux sandbox")
    def test_linux(self):
        self.linux_letters()

    @unittest.skipUnless(
        os.getenv("V3_DOCKER_TESTS") == "1" and os.getenv("VMK_LIVE_ARM"),
        "requires an explicitly selected local adapter on the dedicated runner",
    )
    def test_live_proposal(self):
        from experiments.counterexample_sft.phase2.student_server import checked_adapter

        _, digest = checked_adapter(os.environ["VMK_LIVE_ARM"])
        self.linux_letters(digest)

    def linux_letters(self, digest=None):
        folder = self.root / "letters"
        folder.mkdir()
        (folder / "statement.md").write_bytes(STATEMENT)
        (folder / "letters-correct.py").write_text("print(input().count('x'))\n")
        (folder / "letters-variant.py").write_text(VARIANT)
        task = TaskSet.load(folder, {})
        contract = GeneratedContract()
        trace = Trace("student", self.root, self.cfg)
        deadline = time.monotonic() + (480 if digest else 120)
        provider = scripted_provider()
        scripted = list(provider.items)[:4]
        if digest:
            self.opts.update(timeout_seconds=400, max_wall_seconds=470)
            service = select_transport(self.opts)

            class WithLiveProposal(QueueProvider):
                def complete(this, request):
                    if len(this.requests) < 4:
                        return super().complete(request)
                    self.assertNotIn("tools", request)
                    self.assertEqual(request["messages"], direct_messages(STATEMENT.decode(), VARIANT))
                    this.requests.append(request)
                    reply = service.complete(request)
                    self.assertEqual(reply.envelope["adapter_sha256"], digest)
                    this.proposal = reply.text
                    return reply

            provider = WithLiveProposal(*scripted)
        else:
            provider = QueueProvider(*scripted, raw("xx\n"))
        with ExperimentEngine(
            task, self.cfg, Artifacts(self.root), trace, contract=contract, deadline=deadline
        ) as engine:
            tools = ExperimentTools(engine, self.cfg, contract, deadline)
            with tools.helpers:
                stats = run_agent(tools, max_calls=5, provider=provider, model_config=self.opts)
            self.assertEqual(stats["provider_errors"], 0, stats)
            self.assertEqual(stats["adapter_proposals"], 1, stats)
            self.assertEqual(stats["tool_calls"], 4)
            self.assertEqual(stats["llm_calls"], 5)
            text = provider.proposal if digest else "xx\n"
            record = json.loads((self.root / "agent/calls/005/proposal.json").read_bytes())
            self.assertEqual(record["stdin_sha256"], sha256(text.encode()).hexdigest())
            valid = bool(re.fullmatch(r"[a-z]{1,32}(?:\r?\n)?", text))
            hit = valid and text.count("x") > 1
            result = engine.solutions[NAME]
            self.assertEqual(result["failure_type"], "wrong_answer" if hit else None)
            if hit:
                self.assertEqual((self.root / result["artifact"]).read_bytes(), text.encode())
            if digest:
                print(
                    json.dumps(
                        dict(
                            arm=os.environ["VMK_LIVE_ARM"],
                            adapter=digest,
                            synthetic=True,
                            calls=stats["llm_calls"],
                            scripted=4,
                            generated=1,
                            stdin_sha256=record["stdin_sha256"],
                            valid=valid,
                            hit=hit,
                        )
                    )
                )
