"""Loopback-only reference server for the optional student harness route.

No API keys or online model downloads. One pinned model and one PEFT adapter per process.
"""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import sys
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from harness.student import LocalStudent  # noqa: E402

FILES = {
    "config.json": "8f85440a3222d18772e964b1ef0b4b1574a1c5e6260c99aa23fcddd05c28b8ae",
    "generation_config.json": "fdaccbcb02f3e1e7914ccb0f69ebe899071ffd27cf825166d823163e156870f2",
    "model.safetensors.index.json": "7b85f79fd7612df2e5d7f03d7f92d65c8967f790a331146ca7f45658823060d3",
    "tokenizer_config.json": "959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model-00001-of-00002.safetensors": "5b684409377e037e5ed75d680a070126e841dab17e8cb9a818868deadf01ab39",
    "model-00002-of-00002.safetensors": "8bc5227aae6174eaf0b589fd4fbeb0de046a1fc951a67f2d2538acad811e1068",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def adapter_path(arm):
    if arm == "adapter":
        return HERE.parent / "study" / "adapter"
    if arm in {"one", "three"}:
        return HERE.parent / "phase3" / "results" / arm / "best"
    if arm not in {"sft", "grpo"}:
        raise ValueError("Unknown adapter")
    return HERE / "results" / arm


def checked_adapter(arm):
    folder = adapter_path(arm)
    manifest = json.loads((HERE / "v2.json").read_bytes())
    value = digest(folder / "adapter_model.safetensors")
    if arm == "adapter":
        expected = "8b6881bb8b7ae7afe0a8a3f7db3faa5be89d7e6bd98436b0ae8c19c1faa63b16"
    elif arm in {"one", "three"}:
        report = json.loads((folder.parent / "history.json").read_bytes())
        cfg = json.loads((folder / "adapter_config.json").read_bytes())
        layers = [35] if arm == "one" else [33, 34, 35]
        if not (
            report["complete"]
            and report["config"]["arm"] == arm
            and report["config"]["layers"] == cfg["layers_to_transform"] == layers
            and cfg["r"] == 8
            and cfg["lora_alpha"] == 16
            and sorted(cfg["target_modules"]) == ["k_proj", "o_proj", "q_proj", "v_proj"]
        ):
            raise ValueError("Unexpected depth adapter configuration")
        expected = report["sha256"]
        frozen = HERE.parent / "phase3" / "generations.json"
        if frozen.is_file():
            entry = json.loads(frozen.read_bytes())["protocol"]["adapters"][arm]
            if entry["weights_sha256"] != value or entry["config_sha256"] != digest(
                folder / "adapter_config.json"
            ):
                raise ValueError("Published depth adapter changed")
    else:
        metrics = json.loads((folder.parent / (arm + "_metrics.json")).read_bytes())
        expected = metrics["conditions"][-1]["sha256"] if arm == "sft" else metrics["sha256"]
    if value != expected:
        raise ValueError("Unexpected adapter")
    for ds in ["atcoder", "codeforces"]:
        entry = manifest.get(f"{ds}/{arm}")
        if entry and entry["metadata"]["adapter_sha256"] != value:
            raise ValueError("Adapter differs from the evaluated version")
    return folder, value


def history(messages):
    """The Qwen template serializes a structured arguments object, not a JSON string."""
    result = []
    for msg in messages:
        m = {**msg, "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            m["tool_calls"] = []
            for call in msg["tool_calls"]:
                fn = call["function"]
                params = fn["arguments"]
                if isinstance(params, str):
                    params = json.loads(params)
                if not isinstance(params, dict):
                    raise ValueError("Expected object arguments")
                m["tool_calls"].append({"function": dict(fn, arguments=params)})
        result.append(m)
    return result


def tool_prefix(request):
    choice = request.get("tool_choice", "auto")
    if choice == "auto":
        return ""
    if choice != "required" or not request.get("tools"):
        raise ValueError("Invalid tool choice")
    # The caller requests a native call. Constrain only the start of the serialization.
    # The model still generates the name, arguments, and closing delimiter.
    return '<tool_call>\n{"name": "'


def serialization(text, prefix, stopped):
    # A required single JSON call can terminate at EOS instead of the optional
    # closing delimiter. Parse the entire object below. Never complete JSON
    # or accept a length-truncated sequence.
    if stopped and prefix and text.startswith(prefix) and "</tool_call>" not in text:
        return "single_json_eos"
    return "tagged" if prefix else "auto"


def completion(text, tools, stopped, prefix=""):
    message = {"role": "assistant", "content": text}
    if not stopped:
        return message, "length"
    if not tools or "<tool_call>" not in text:
        return message, "stop"
    calls = []
    if serialization(text, prefix, stopped) == "single_json_eos":
        parts = ["", text.removeprefix("<tool_call>"), ""]
    else:
        parts = re.split(r"<tool_call>(.*?)</tool_call>", text, flags=re.S)
    if len(parts) == 1 or any("<tool_call>" in part or "</tool_call>" in part for part in parts[::2]):
        return message, "stop"
    for raw in parts[1::2]:
        try:
            fn = json.loads(raw)
            if (
                not isinstance(fn, dict)
                or set(fn) != {"name", "arguments"}
                or not isinstance(fn["name"], str)
                or not fn["name"]
                or not isinstance(fn["arguments"], dict)
            ):
                return message, "stop"
        except (ValueError, KeyError, TypeError):
            return message, "stop"
        calls.append(
            dict(
                type="function",
                id="call_" + uuid.uuid4().hex,
                function={"name": fn["name"], "arguments": json.dumps(fn["arguments"], ensure_ascii=False)},
            )
        )
    return dict(message, content="".join(parts[::2]).strip() or None, tool_calls=calls), "tool_calls"


class Student:
    def __init__(self, base, arm, device, seed):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter, self.sha = checked_adapter(arm)
        for file, expected in FILES.items():
            if digest(base / file) != expected:
                raise ValueError(f"Unexpected {file}")
        torch.manual_seed(seed)
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        dtype = torch.float16 if device == "cuda" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(
            base,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=dtype,
        ).to(device)
        self.model = PeftModel.from_pretrained(
            model, str(adapter), local_files_only=True, is_trainable=False
        ).eval()
        print(
            json.dumps({"arm": arm, "adapter_sha256": self.sha, "device": device, "seed": seed}), flush=True
        )

    def answer(self, request):
        import torch
        from transformers import GenerationConfig

        if request["model"] != LocalStudent.model or request.get("stream") or request.get("n", 1) != 1:
            raise ValueError("Unsupported request")
        limit = request["max_tokens"]
        temp = float(request["temperature"])
        p = float(request.get("top_p", 1.0))
        if type(limit) is not int or not 1 <= limit <= 8192 or not (0 <= temp <= 2 and 0 < p <= 1):
            raise ValueError("Unsupported generation options")
        tools = request.get("tools")
        prefix = tool_prefix(request)
        prompt = self.tok.apply_chat_template(
            history(request["messages"]),
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.tok(prompt + prefix, add_special_tokens=False, return_tensors="pt").input_ids.to(
            self.device
        )
        n = inputs.size(1)
        if n + limit > self.model.config.max_position_embeddings:
            raise ValueError("Context limit")
        opts = dict(temperature=temp, top_p=p, top_k=0) if temp > 0 else {}
        config = GenerationConfig(
            do_sample=temp > 0,
            max_new_tokens=limit,
            pad_token_id=151643,
            eos_token_id=[151645, 151643],
            **opts,
        )
        with torch.inference_mode():
            ids = self.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=config
            )[0, n:].tolist()
        stopped = bool(ids and ids[-1] in config.eos_token_id)
        text = self.tok.decode(
            ids[:-1] if stopped else ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        message, reason = completion(prefix + text, tools, stopped, prefix)
        usage = dict(prompt_tokens=n, completion_tokens=len(ids), total_tokens=n + len(ids))
        return dict(
            model=LocalStudent.model,
            adapter_sha256=self.sha,
            assistant_prefix=prefix,
            serialization=serialization(prefix + text, prefix, stopped) if tools else "raw",
            id="local-" + uuid.uuid4().hex,
            usage=usage,
            choices=[dict(index=0, finish_reason=reason, message=message)],
        )


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def do_POST(self):
        if self.path != LocalStudent.path or self.headers.get("Authorization") != "Bearer local":
            self.send_error(403)
            return
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 2**20:
                raise ValueError("Request size")
            body = json.dumps(self.server.student.answer(json.loads(self.rfile.read(size)))).encode()
        except (KeyError, TypeError, IndexError, ValueError):
            self.send_error(400)
            return
        except RuntimeError:
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--arm", choices=["adapter", "sft", "grpo", "one", "three"], required=True)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--seed", type=int, default=20261208)
    args = cli.parse_args()
    with HTTPServer(("127.0.0.1", 8000), Handler) as server:
        server.student = Student(args.model, args.arm, args.device, args.seed)
        print("Serving local harness", flush=True)
        server.serve_forever()
