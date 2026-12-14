"""Offline protocol tests and an optional synthetic native call on a real model."""

from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
from student_server import LocalStudent, checked_adapter, completion, history, tool_prefix  # noqa: E402
from harness.agent import validate_turn  # noqa: E402


class Interface(unittest.TestCase):
    def test_return_and_replay(self):
        message, reason = completion(
            '<tool_call>\n{"name":"test", "arguments":{"word":"abc"}}\n</tool_call>', True, True
        )
        self.assertEqual(reason, "tool_calls")
        fn = message["tool_calls"][0]["function"]
        self.assertEqual(json.loads(fn["arguments"]), {"word": "abc"})
        mapped = history([message])
        self.assertEqual(mapped[0]["tool_calls"][0]["function"]["arguments"], {"word": "abc"})
        self.assertIsInstance(fn["arguments"], str)

    def test_text_stays_exact(self):
        for text in ["xx\n\n", "a\r\n", '<tool_call>{"name":"x","arguments":{}}</tool_call>']:
            message, reason = completion(text, False, True)
            self.assertEqual((message["content"], reason), (text, "stop"))
            self.assertNotIn("tool_calls", message)
            message, reason = completion(text, True, False)
            self.assertEqual(reason, "length")
            self.assertNotIn("tool_calls", message)

    def test_tool_mode(self):
        self.assertEqual(tool_prefix({}), "")
        self.assertEqual(tool_prefix({"tools": [1], "tool_choice": "auto"}), "")
        self.assertEqual(tool_prefix({"tools": [1], "tool_choice": "required"}), '<tool_call>\n{"name": "')
        with self.assertRaises(ValueError):
            tool_prefix({"tool_choice": "required"})
        message, _ = completion('```json\n{"name":"test","arguments":{}}\n```', True, True)
        self.assertNotIn("tool_calls", message)

    def test_required_json_at_eos(self):
        prefix = tool_prefix({"tool_choice": "required", "tools": [1]})
        text = prefix + 'test", "arguments":{"word":"abc"}}\n'
        msg, reason = completion(text, True, True, prefix)
        self.assertEqual(reason, "tool_calls")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "test")
        for value, stop, pref in [
            (text, False, prefix),
            (text, True, ""),
            (text + "explanation", True, prefix),
            (text.rstrip()[:-1], True, prefix),
            (text + text, True, prefix),
        ]:
            msg, reason = completion(value, True, stop, pref)
            self.assertNotIn("tool_calls", msg)

    def test_incomplete(self):
        for text in ["<tool_call>bad</tool_call>", "<tool_call>{", "<tool_call>[]</tool_call>"]:
            message, reason = completion(text, True, True)
            self.assertNotIn("tool_calls", message)
            self.assertEqual(reason, "stop")

    def test_depth_adapters(self):
        for arm, step in (("one", 480), ("three", 160)):
            folder, digest = checked_adapter(arm)
            self.assertEqual(folder.name, "best")
            self.assertEqual(len(digest), 64)
            self.assertEqual(json.loads((folder.parent / "history.json").read_bytes())["best_step"], step)
        with self.assertRaises(ValueError):
            checked_adapter("last")

    def test_first_adapter(self):
        self.assertEqual(len(checked_adapter("adapter")[1]), 64)


def probe(arm):
    """Ask the live model for one tool call. Never execute generated tool arguments."""
    route = LocalStudent({"timeout_seconds": 400})
    response = route.complete(
        dict(
            model=route.model,
            max_tokens=64,
            temperature=0,
            messages=[
                {"role": "system", "content": "Only call the requested function."},
                {
                    "role": "user",
                    "content": "Call check_contract exactly once with an empty arguments object.",
                },
            ],
            tools=[
                dict(
                    type="function",
                    function=dict(
                        name="check_contract",
                        description="Test a synthetic contract.",
                        parameters={"type": "object", "properties": {}, "additionalProperties": False},
                    ),
                )
            ],
            tool_choice="required",
        )
    )
    if response.envelope.get("adapter_sha256") != checked_adapter(arm)[1]:
        raise ValueError("Unexpected weights")
    try:
        (call,) = validate_turn(response)
        fn = call["function"]
        ok = fn["name"] == "check_contract" and json.loads(fn["arguments"]) == {}
    except (ValueError, TypeError):
        ok = False
    # This request always contains only the fixed synthetic tool, no user problem.
    print(
        json.dumps(
            dict(
                arm=arm,
                native_call=ok,
                serialization=response.envelope.get("serialization"),
                reason=response.finish_reason,
                usage=response.usage,
                diagnostic=None if ok else (response.text or "")[:320],
            )
        )
    )
    if not ok:
        raise SystemExit("Synthetic native call was missing or malformed")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(sys.argv[2])
    else:
        unittest.main()
