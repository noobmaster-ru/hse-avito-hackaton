"""Train a response-only NF4 LoRA adapter or sample one arm on a single NVIDIA GPU."""
import argparse
import fcntl
import json
import math
import os
import platform
import random
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path

from model_io import CONFIG, attempt_seed, fingerprint, prompt_tokens, read_rows
from model_io import save_json, sha256_file, training_tokens


BASE = CONFIG["base"]
HERE = Path(__file__).resolve().parent


def base_spec(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("Enable an NVIDIA GPU in the Colab runtime before running this cell")
    # T4 can allocate emulated bfloat16 tensors but needs fp16 matrix kernels.
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = "bfloat16" if native_bf16 else "float16"
    return {"repo": BASE["repo"], "revision": BASE["revision"], "quantization": "bnb-nf4",
            "double_quantization": True, "compute_dtype": dtype, "attention": "sdpa"}


def load_base(spec):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    kwargs = {"revision": spec["revision"], "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], **kwargs)
    dtype = getattr(torch, spec["compute_dtype"])
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo"], **kwargs, quantization_config=quant, device_map={"": 0},
        dtype=dtype, attn_implementation=spec["attention"], use_safetensors=True,
    )
    return model, tokenizer


def runtime(torch):
    packages = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "tokenizers")
    return {"versions": {p: version(p) for p in packages}, "python": platform.python_version(),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}


def read_split(path, split, tokenizer):
    rows = []
    problems = set()
    for row in read_rows(path):
        pid = row["problem_id"]
        if row.get("split") != split or not isinstance(pid, str) or not pid:
            raise ValueError(f"{path}: expected a {split} row with a problem ID")
        ids, prefix = training_tokens(tokenizer, row["messages"])
        if len(ids) > CONFIG["context"]:
            raise ValueError(f"{row['pair_id']} exceeds context")
        rows.append((row["pair_id"], ids, prefix))
        problems.add(pid)
    if not rows:
        raise ValueError(f"Empty {split} split")
    return rows, problems


def loss_for(model, device, row):
    import torch

    _, ids, prefix = row
    tokens = torch.tensor([ids], device=device)
    n = len(ids) - prefix
    # Last input-token position of the prompt predicts the first stdin token.
    logits = model(input_ids=tokens[:, :-1], logits_to_keep=n, use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), tokens[0, prefix:])


def validate(model, device, rows):
    import torch

    model.eval()
    total, tokens = 0.0, 0
    with torch.inference_mode():
        for row in rows:
            n = len(row[1]) - row[2]
            total += loss_for(model, device, row).item() * n
            tokens += n
    value = total / tokens
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite validation loss")
    return value


def adapter_hash(path):
    names = ("adapter_config.json", "adapter_model.safetensors")
    return fingerprint({name: sha256_file(path / name) for name in names})


def check_selection(path, spec, *, allow_smoke=False):
    selected = json.loads((path / "selection.json").read_text())
    if (selected["base"] != spec or selected["adapter_sha256"] != adapter_hash(path)
            or selected["mode"] not in ({"main", "smoke"} if allow_smoke else {"main"})
            or not selected.get("complete")):
        raise ValueError("Adapter is incomplete, comes from another base, or fails verification")
    return selected


def train(args, spec):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    seed = CONFIG["seed"]
    opts = CONFIG["train"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model, tokenizer = load_base(spec)
    train_rows, train_problems = read_split(args.train, "train", tokenizer)
    val_rows, val_problems = read_split(args.validation, "validation", tokenizer)
    if train_problems & val_problems or {r[0] for r in train_rows} & {r[0] for r in val_rows}:
        raise ValueError("Train and validation must use disjoint problems and pair IDs")

    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    depth = model.config.num_hidden_layers
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=opts["rank"], lora_alpha=opts["alpha"], lora_dropout=opts["dropout"],
        target_modules=opts["targets"], layers_pattern="layers",
        layers_to_transform=list(range(depth - opts["num_layers"], depth)), bias="none",
    )
    model = get_peft_model(model, lora)
    weights = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if (len(weights) != 2 * opts["num_layers"] * len(opts["targets"])
            or any(".lora_" not in k for k in weights)):
        raise RuntimeError("The trainable parameters do not match the requested adapter")
    initial = {k: v.detach().cpu().clone() for k, v in weights.items()}
    optimizer = torch.optim.AdamW(weights.values(), lr=opts["learning_rate"], weight_decay=opts["weight_decay"])
    order = []
    for _ in range(opts["epochs"]):
        epoch = train_rows.copy()
        rng.shuffle(epoch)
        order.extend(epoch)
    mode = "smoke" if args.smoke else "main"
    if args.smoke:
        order = [order[i % len(order)] for i in range(2)]
        val_rows = val_rows[:1]

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ckpt = out / "best"
    train_config = {"base": spec, "runtime": runtime(torch), "mode": mode, "seed": seed,
                    "train": opts, "context": CONFIG["context"], "steps": len(order),
                    "train_sha256": sha256_file(args.train), "validation_sha256": sha256_file(args.validation),
                    "train_problems": sorted(train_problems), "validation_problems": sorted(val_problems),
                    "trainable_parameters": sum(v.numel() for v in weights.values())}
    save_json(out / "training_config.json", train_config)
    _, ids, prefix = order[0]
    save_json(out / "mask_example.json", {"pair_id": order[0][0], "prefix_tokens": prefix,
              "input_ids": ids, "labels": [-100] * prefix + ids[prefix:]})
    best = math.inf
    selection = None
    with (out / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step, row in enumerate(order, 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, "cuda:0", row)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite training loss at {step}")
            loss.backward()
            optimizer.step()
            item = {"step": step, "train_loss": value, "target_tokens": len(row[1]) - row[2], "pair_id": row[0]}
            if step % opts["validate_every"] == 0 or step == len(order):
                val = validate(model, "cuda:0", val_rows)
                item["validation_loss"] = val
                if val < best:
                    best = val
                    changed = []
                    for name, weight in weights.items():
                        w = weight.detach().cpu()
                        if not torch.isfinite(w).all().item():
                            raise FloatingPointError(f"Nonfinite weights in {name}")
                        if not torch.equal(w, initial[name]):
                            changed.append(name)
                    if not changed:
                        raise RuntimeError("The optimizer did not change the adapter")
                    model.save_pretrained(ckpt, safe_serialization=True, save_embedding_layers=False)
                    selection = {"base": spec, "mode": mode, "step": step, "validation_loss": val,
                                 "updated_matrices": changed, "adapter_sha256": adapter_hash(ckpt),
                                 "selection_problems": sorted(train_problems | val_problems),
                                 "training_config_sha256": sha256_file(out / "training_config.json")}
            log.write(json.dumps(item, allow_nan=False) + "\n")
            print(json.dumps(item), flush=True)

    del optimizer, weights, model, loss, weight
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    base, tokenizer = load_base(spec)
    if adapter_hash(ckpt) != selection["adapter_sha256"]:
        raise ValueError("Adapter checksum changed before reload")
    model = PeftModel.from_pretrained(base, ckpt).eval()
    pair_id, ids, prefix = val_rows[0]
    with torch.inference_mode():
        stdin = sample(model, tokenizer, ids[:prefix], greedy=True)
    save_json(out / "reload_check.json", {"pair_id": pair_id, "stdin": stdin,
                                         "adapter_sha256": selection["adapter_sha256"]})
    save_json(ckpt / "selection.json", {**selection, "complete": True})


def sample(model, tokenizer, ids, *, greedy=False):
    import torch
    from transformers import GenerationConfig

    cfg = CONFIG["generation"]
    tokens = torch.tensor([ids], device="cuda:0")
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    options = {} if greedy else dict(temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=0)
    decoding = GenerationConfig(max_new_tokens=16 if greedy else cfg["max_tokens"],
                                do_sample=not greedy, eos_token_id=stops, pad_token_id=tokenizer.pad_token_id,
                                **options)
    output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), generation_config=decoding)
    tail = output[0, len(ids):].tolist()
    if tail and tail[-1] in stops:
        tail.pop()
    return tokenizer.decode(tail, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def likelihood(args, spec):
    """Teacher-forced, token-weighted NLL on a frozen set of published held-out inputs."""
    import torch
    from peft import PeftModel

    selected = check_selection(args.adapter_dir, spec) if args.adapter_dir else None
    model, tokenizer = load_base(spec)
    rows, problems = read_split(args.targets, "test", tokenizer)
    if selected:
        if problems.intersection(selected["selection_problems"]):
            raise ValueError("Held-out target problem occurred during training or model selection")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    nll = validate(model, "cuda:0", rows)
    value = {"metric": "published_target_nll_nats_per_token", "nll": nll,
             "target_tokens_including_eos": sum(len(ids) - prefix for _, ids, prefix in rows),
             "pairs": len(rows), "problems": len(problems), "targets_sha256": sha256_file(args.targets),
             "model": "adapter" if selected else "base", "base": spec, "runtime": runtime(torch),
             "adapter_sha256": selected["adapter_sha256"] if selected else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, value)
    print(json.dumps(value, ensure_ascii=False))


def copy_checkpoint(source, dest):
    """Publish a complete file across filesystems; failed copies never become checkpoints."""
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as pending:
        tmp = Path(pending.name)
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def collect(out, metadata, prompts, draw, cache=None):
    """Checkpoint each completed pair and publish one ordered JSONL after completion."""
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = out.with_suffix(out.suffix + ".parts")
    parts.mkdir(exist_ok=True)
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    if cache is not None:
        # Keep locks on the local filesystem. Each base/adapter protocol has its own persistent cache.
        cache = cache / fingerprint(metadata)
        cache.mkdir(parents=True, exist_ok=True)
    with (parts / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if meta_path.exists():
            if json.loads(meta_path.read_text()) != metadata:
                raise ValueError("Existing sampled arm used different weights, prompts, runtime or settings")
        elif out.exists() or any(p.name != ".lock" for p in parts.iterdir()):
            raise ValueError("Orphaned output or pair checkpoints")
        else:
            save_json(meta_path, metadata)
        arm = metadata["model"]
        protocol = metadata["protocol_sha256"]
        attempts = range(1, CONFIG["generation"]["attempts"] + 1)
        with tempfile.NamedTemporaryFile("w", dir=out.parent, encoding="utf-8", delete=False) as combined:
            tmp = Path(combined.name)
            try:
                for index, (pair_id, ids) in enumerate(prompts, 1):
                    file = parts / (fingerprint(pair_id) + ".json")
                    keys = [{"model": arm, "protocol_sha256": protocol, "pair_id": pair_id,
                             "attempt": a, "seed": attempt_seed(pair_id, a)} for a in attempts]
                    if cache is not None and not file.exists() and (cache / file.name).is_file():
                        copy_checkpoint(cache / file.name, file)
                    if file.exists():
                        rows = json.loads(file.read_text())
                        if (not isinstance(rows, list) or len(rows) != len(keys) or any(
                                not isinstance(r.get("stdin"), str) or any(r.get(k) != v for k, v in key.items())
                                for r, key in zip(rows, keys))):
                            raise ValueError(f"Corrupt pair checkpoint: {file}")
                    else:
                        rows = [{**key, "stdin": draw(ids, key["seed"])} for key in keys]
                        save_json(file, rows)
                    if cache is not None and not (cache / file.name).is_file():
                        copy_checkpoint(file, cache / file.name)
                    for row in rows:
                        combined.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"{arm}: {index}/{len(prompts)} pairs", flush=True)
                combined.close()
                if out.exists():
                    if sha256_file(out) != sha256_file(tmp):
                        raise ValueError("Existing output disagrees with pair checkpoints")
                else:
                    os.replace(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)


def generation_messages(row, statement_only):
    """Keep the original instruction, problem, pair ID and seeds fixed when withholding code."""
    messages = row["messages"]
    if not statement_only:
        return messages
    if not row["problem_id"].startswith("CF-") or [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("The statement-only comparison requires a Codeforces test prompt")
    statement, marker, source = messages[1]["content"].partition("\n\nProposed Python solution:\n")
    if not marker or not source.strip() or not statement.startswith("Problem statement:\n"):
        raise ValueError(f"Missing solution boundary for {row['pair_id']}")
    return [messages[0], {"role": "user", "content": statement}]


def generate(args, spec):
    import torch
    from peft import PeftModel

    selected = check_selection(args.adapter_dir, spec) if args.adapter_dir else None
    model, tokenizer = load_base(spec)
    if selected:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()
    prompts = []
    for row in read_rows(args.pairs):
        if row.get("split") != "test" or not row.get("problem_id"):
            raise ValueError("Evaluation expects a frozen test prompt manifest")
        if selected and row["problem_id"] in selected["selection_problems"]:
            raise ValueError("Test problem seen during training or checkpoint selection")
        ids = prompt_tokens(tokenizer, generation_messages(row, args.statement_only))
        if len(ids) + CONFIG["generation"]["max_tokens"] > CONFIG["context"]:
            raise ValueError(f"{row['pair_id']} exceeds the frozen context budget")
        prompts.append((row["pair_id"], ids))
    if not prompts:
        raise ValueError("Empty test file")
    protocol = {"backend": "transformers-bnb", "base": spec, "generation": CONFIG["generation"],
                "context": CONFIG["context"], "seed": CONFIG["seed"], "runtime": runtime(torch),
                "pairs_sha256": sha256_file(args.pairs), "template_sha256": fingerprint(tokenizer.chat_template),
                "generator_sha256": sha256_file(Path(__file__)), "tokenization_sha256": sha256_file(HERE / "model_io.py")}
    arm = "adapter" if selected else "base"
    if args.statement_only:
        arm = "adapter_statement_only"
    meta = {"protocol": protocol, "protocol_sha256": fingerprint(protocol), "model": arm,
            "adapter_sha256": selected["adapter_sha256"] if selected else None}

    def draw(ids, seed):
        torch.manual_seed(seed)
        with torch.inference_mode():
            return sample(model, tokenizer, ids)

    collect(args.out, meta, prompts, draw, args.checkpoint_cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    for flag in ("train", "validation", "out"):
        trainer.add_argument("--" + flag, type=Path, required=True)
    trainer.add_argument("--smoke", action="store_true", help="two optimizer updates and a separate adapter reload")
    generator = commands.add_parser("generate")
    for flag in ("pairs", "out"):
        generator.add_argument("--" + flag, type=Path, required=True)
    generator.add_argument("--adapter-dir", type=Path)
    generator.add_argument("--statement-only", action="store_true", help="withhold the proposed Codeforces solution")
    generator.add_argument("--checkpoint-cache", type=Path, help="restore each completed pair across sessions")
    scorer = commands.add_parser("likelihood", help="held-out published-target negative log likelihood")
    scorer.add_argument("--targets", type=Path, required=True)
    scorer.add_argument("--out", type=Path, required=True)
    scorer.add_argument("--adapter-dir", type=Path)
    args = parser.parse_args()
    if args.command == "generate" and args.statement_only and not args.adapter_dir:
        parser.error("--statement-only requires the same adapter used for the code-visible comparison")
    if args.out.resolve().is_relative_to(HERE.parents[2]):
        parser.error("Choose an output path outside the source repository")
    if args.command == "generate" and args.checkpoint_cache is not None and args.checkpoint_cache.resolve().is_relative_to(HERE.parents[2]):
        parser.error("Choose a checkpoint cache outside Git")
    if args.command == "train" and args.out.exists():
        parser.error("Training requires a fresh output directory")
    import torch

    spec = base_spec(torch)
    if args.command == "train":
        train(args, spec)
    elif args.command == "likelihood":
        likelihood(args, spec)
    else:
        generate(args, spec)


if __name__ == "__main__":
    main()
