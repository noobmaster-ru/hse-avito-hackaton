"""Model identity, chat tokenization and run metadata shared by both arms."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

CONFIG = json.loads(Path(__file__).with_name("mlx_config.json").read_text())


def sha256_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def save_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def read_rows(path):
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row["pair_id"], str) or row["pair_id"] in seen:
                raise ValueError(f"Bad or repeated pair_id in {path}")
            seen.add(row["pair_id"])
            yield row


def verify_model(path):
    manifest = json.loads((path / "base_manifest.json").read_text())
    if manifest["base"] != CONFIG["base"]:
        raise ValueError("Different base model revision or quantization")
    for name, digest in manifest["files"].items():
        if sha256_file(path / name) != digest:
            raise ValueError(f"Base artifact changed: {name}")
    return manifest


def runtime():
    import mlx.core as mx

    packages = ("mlx", "mlx-lm", "transformers", "huggingface-hub", "tokenizers", "numpy")
    return {"versions": {p: version(p) for p in packages}, "python": platform.python_version(),
            "platform": platform.platform(), "device": mx.device_info()}


def attempt_seed(pair_id, attempt):
    return int(fingerprint([CONFIG["seed"], pair_id, attempt])[:8], 16)


def prompt_tokens(tokenizer, messages):
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected exactly system and user messages")
    for message in messages:
        if not isinstance(message["content"], str) or not message["content"]:
            raise ValueError("Empty or invalid message")
        if any(s in message["content"] for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
            raise ValueError("Unescaped special token in model input")
    return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


def training_tokens(tokenizer, messages):
    if messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
        raise ValueError("Expected a non-empty assistant stdin")
    prefix = prompt_tokens(tokenizer, messages[:-1])
    target = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
    if tokenizer.eos_token_id in target:
        raise ValueError("End-of-turn control token in target")
    # Encode the two halves separately so the conditioning tokens are exactly
    # those supplied to generate(). No padding or chat-template suffix newline.
    ids = prefix + target + [tokenizer.eos_token_id]
    if tokenizer.decode(target, skip_special_tokens=False, clean_up_tokenization_spaces=False) != messages[-1]["content"]:
        raise ValueError("Tokenizer changed stdin bytes")
    return ids, len(prefix)
