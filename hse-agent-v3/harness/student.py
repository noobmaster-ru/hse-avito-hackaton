"""Single-model local LoRA route. A directed stdin turn is separate from native tool calls."""

from collections import deque
from hashlib import sha256
import http.client
import json
import time

from .arguments import validate
from .runtime.openrouter import ChatCompletions, ProviderError
from .runtime.trace import environment_secrets, sanitize

SYSTEM = (
    "Find a new valid input that makes the proposed Python program terminate normally "
    "and print a wrong answer. Consider boundary cases and the specific code. "
    "Do not copy a sample. Return only the exact stdin, with all required lines. "
    "No explanation, output, labels or Markdown."
)


class LocalStudent(ChatCompletions):
    provider = "vmk"
    model = "vmk-counterexample-3b"
    name = "VMK LoRA"
    host = "127.0.0.1"
    path = "/v1/chat/completions"

    @staticmethod
    def load_key():
        # This loopback-only transport does not read the environment or any credential files.
        return "local"

    def connect(self):
        return http.client.HTTPConnection(self.host, 8000, timeout=self.timeout)

    def complete(self, request):
        result = super().complete(request)
        if result.envelope.get("model") != self.model:
            raise ProviderError("Unexpected local model identity")
        return result


def direct_messages(statement, source):
    for marker in ("\nEXAMPLES:", "\nExamples:"):
        statement = statement.partition(marker)[0]
    content = "Problem statement:\n" + statement.rstrip() + "\n\nProposed Python solution:\n" + source
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


class Proposals:
    def __init__(self):
        self.queue = deque()
        self.seen = set()

    def remember(self, result, record):
        if not isinstance(result, dict) or result.get("language") != "py":
            return
        target, source = result.get("target"), result.get("source")
        if not target or not isinstance(source, str) or not source or target in self.seen:
            return
        self.queue.append((target, source, record["call_id"], record["tool_call_id"]))
        self.seen.add(target)

    def request(self, engine, cfg, offered):
        if "run_family" not in offered or engine.stage != "TARGET":
            return None
        while self.queue and self.queue[0][0] not in engine.targets_after_screen:
            self.queue.popleft()
        if not self.queue:
            return None
        return {
            "model": LocalStudent.model,
            "temperature": 0.7,
            "top_p": 0.95,
            "max_tokens": min(256, cfg["max_tokens"]),
            "messages": direct_messages(engine.context["statement"], self.queue[0][1]),
        }

    def apply(self, engine, profile, offered, reply, number, event, deadline, stats):
        target, source, origin, tool_id = self.queue.popleft()
        if (
            reply.tool_calls
            or reply.has_tool_calls
            or reply.finish_reason != "stop"
            or not isinstance(reply.text, str)
        ):
            raise ValueError("Expected complete stdin from the adapter")
        text = reply.text
        if not text.strip() or sanitize(text, environment_secrets()) != text:
            raise ValueError("Missing or sensitive adapter response")
        if engine.complete or time.monotonic() >= deadline or target not in engine.targets_after_screen:
            return 0
        args = {"family": "explicit", "target": target, "inputs": [text]}
        validate(offered["run_family"], args)
        record = {
            "kind": "adapter_proposal",
            "call_id": number,
            "read_call_id": origin,
            "read_tool_id": tool_id,
            "target": target,
            "source_sha256": sha256(source.encode()).hexdigest(),
            "stdin_sha256": sha256(text.encode()).hexdigest(),
        }
        engine.call_origin = record
        result = sanitize(engine.dispatch("run_family", args), environment_secrets())
        stats["adapter_proposals"] += 1
        engine.files.json(f"agent/calls/{number:03}/proposal.json", {**record, "observation": result})
        engine.trace.event("adapter_proposal", record, result, parent_id=event)
        profile.messages.append(
            {
                "role": "user",
                "content": "Directed test observation from the harness\n"
                + json.dumps({"target": target, "stdin": text, "result": result}, ensure_ascii=False),
            }
        )
        if isinstance(result, dict) and "error" in result:
            stats["tool_errors"] += 1
            return 0
        return 1
