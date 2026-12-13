"""Response-only LoRA. The parent starts separate training and reload processes."""
import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

from model_io import CONFIG, fingerprint, prompt_tokens, read_rows, runtime, save_json
from model_io import sha256_file, training_tokens, verify_model


def encoded_rows(path, tokenizer):
    examples = []
    for row in read_rows(path):
        ids, offset = training_tokens(tokenizer, row["messages"])
        if len(ids) > CONFIG["context"]:
            raise ValueError(f"{row['pair_id']} exceeds context; freeze exclusions in preparation")
        examples.append((row["pair_id"], ids, offset))
    if not examples:
        raise ValueError(f"Empty split: {path}")
    return examples


def train(args):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    start = time.monotonic()
    out = args.out
    model_manifest = verify_model(args.model_dir)
    opts = CONFIG["train"]
    seed = CONFIG["seed"]
    mx.random.seed(seed)
    rng = random.Random(seed)
    model, tokenizer = load(str(args.model_dir))
    train_data = encoded_rows(args.train, tokenizer)
    val_data = encoded_rows(args.validation, tokenizer)
    if {r[0] for r in train_data} & {r[0] for r in val_data}:
        raise ValueError("Overlapping train and validation pairs")
    first = train_data[0]
    target_ids = first[1][first[2]:]
    mask_summary = {"pair_id": first[0], "prefix_tokens": first[2], "target_ids": target_ids,
                    "ignored_label_count": first[2], "full_input_ids": first[1],
                    "labels": [-100] * first[2] + target_ids,
                    "target_decoded": tokenizer.decode(target_ids, skip_special_tokens=False,
                                                       clean_up_tokenization_spaces=False)}
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "mask_example.json", mask_summary)

    adapter_config = {"num_layers": opts["num_layers"], "fine_tune_type": "lora",
                      "lora_parameters": {"rank": opts["rank"], "scale": opts["alpha"] / opts["rank"],
                                          "dropout": opts["dropout"], "keys": opts["targets"]}}
    model.freeze()
    linear_to_lora_layers(model, opts["num_layers"], adapter_config["lora_parameters"])
    initial = dict(tree_flatten(model.trainable_parameters()))
    expected_matrices = opts["num_layers"] * len(opts["targets"]) * 2
    if len(initial) != expected_matrices or any(not k.endswith((".lora_a", ".lora_b")) for k in initial):
        raise RuntimeError(f"Unexpected trainable parameters: {list(initial)}")
    mx.eval(list(initial.values()))

    def loss_fn(net, tokens, prefix_len):
        # Causal shift: final prompt position predicts the first stdin token.
        logits = net(tokens[:, :-1])[:, prefix_len - 1:, :].astype(mx.float32)
        return nn.losses.cross_entropy(logits, tokens[:, prefix_len:], reduction="mean")

    value_grad = nn.value_and_grad(model, loss_fn)
    optimizer = optim.AdamW(learning_rate=opts["learning_rate"], weight_decay=opts["weight_decay"])
    order = []
    for _ in range(opts["epochs"]):
        epoch = train_data.copy()
        rng.shuffle(epoch)
        order.extend(epoch)
    if args.smoke:
        order = [order[i % len(order)] for i in range(2)]
        val_data = val_data[:1]
    ident = fingerprint(model_manifest)
    config = {"protocol": CONFIG, "mode": "smoke" if args.smoke else "main",
              "runtime": runtime(), "base_sha256": ident, "effective_batch_size": 1,
              "train_sha256": sha256_file(args.train), "validation_sha256": sha256_file(args.validation),
              "steps": len(order), "train_rows": len(train_data), "validation_rows_used": len(val_data),
              "trainable_parameters": sum(int(w.size) for w in initial.values()),
              "trainable_dtypes": sorted({str(w.dtype) for w in initial.values()}),
              "trainable_names": sorted(initial)}
    save_json(out / "training_config.json", config)
    best = math.inf
    ckpt = out / "best"
    ckpt.mkdir()
    with (out / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step, (pair_id, ids, offset) in enumerate(order, 1):
            model.train()
            loss, gradients = value_grad(model, mx.array([ids]), offset)
            optimizer.update(model, gradients)
            mx.eval(model.trainable_parameters(), optimizer.state, loss)
            mean = float(loss.item())
            if not math.isfinite(mean):
                raise FloatingPointError(f"Nonfinite training loss at {step}")
            entry = {"step": step, "train_loss": mean, "pair_id": pair_id, "target_tokens": len(ids)-offset}
            if step % opts["validate_every"] == 0 or step == len(order):
                model.eval()
                total_loss = 0.0
                total_tokens = 0
                for _, val_ids, val_offset in val_data:
                    n = len(val_ids) - val_offset
                    total_loss += n * loss_fn(model, mx.array([val_ids]), val_offset).item()
                    total_tokens += n
                val_loss = total_loss / total_tokens
                if not math.isfinite(val_loss):
                    raise FloatingPointError(f"Nonfinite validation loss at {step}")
                entry["validation_loss"] = val_loss
                if val_loss < best:
                    weights = dict(tree_flatten(model.trainable_parameters()))
                    changed = [k for k, w in weights.items() if not mx.array_equal(w, initial[k]).item()]
                    if not changed:
                        raise RuntimeError("The training step did not update any adapter weight")
                    if not all(mx.all(mx.isfinite(w)).item() for w in weights.values()):
                        raise FloatingPointError("Nonfinite adapter weight")
                    best = val_loss
                    tmp = ckpt / "pending.safetensors"
                    mx.save_safetensors(str(tmp), weights)
                    tmp.replace(ckpt / "adapters.safetensors")
                    save_json(ckpt / "adapter_config.json", adapter_config)
                    save_json(ckpt / "selection.json", {"step": step, "validation_loss": best,
                              "base_sha256": ident, "updated_matrices": changed,
                              "adapter_sha256": sha256_file(ckpt / "adapters.safetensors"),
                              "mode": config["mode"]})
            entry["elapsed_seconds"] = round(time.monotonic() - start, 3)
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            print(json.dumps(entry), flush=True)


def reload_and_generate(args):
    import mlx.core as mx
    from mlx_lm import generate, load

    ckpt = args.out / "best"
    selected = json.loads((ckpt / "selection.json").read_text())
    if (fingerprint(verify_model(args.model_dir)) != selected["base_sha256"]
            or sha256_file(ckpt / "adapters.safetensors") != selected["adapter_sha256"]):
        raise ValueError("Reloaded artifacts differ from training selection")
    model, tok = load(str(args.model_dir), adapter_path=str(ckpt))
    row = next(read_rows(args.validation))
    ids = prompt_tokens(tok, row["messages"][:-1])
    mx.random.seed(CONFIG["seed"])
    prediction = generate(model, tok, prompt=ids, max_tokens=16, verbose=False)
    save_json(args.out / "reload_check.json", {"pair_id": row["pair_id"], "stdin": prediction,
              "max_tokens": 16, "decoding": "greedy", "adapter_sha256": selected["adapter_sha256"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "train", "validation", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", choices=["train", "reload"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker == "train":
        train(args)
    elif args.worker == "reload":
        reload_and_generate(args)
    else:
        for stage in ("train", "reload"):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", stage], check=True)


if __name__ == "__main__":
    main()
