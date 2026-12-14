"""Reload both saved PEFT adapters. Verify the selected dev loss and the actual change in W."""

import argparse
import json
import math
from pathlib import Path
import torch

from fit import LastBlock, cache, evaluate, save_json
from portable import Core, DEPTH, load_adapter, sha


@torch.inference_mode()
def measure(model, hidden, trained):
    data, summary, selection = cache(hidden)
    records = json.loads((trained / "sft_metrics.json").read_bytes())
    policy = json.loads((trained / "grpo_metrics.json").read_bytes())
    best = records["conditions"][-1]
    if records["selection"] != selection or records["data"] != summary:
        raise ValueError("Different tokenized examples")
    net = LastBlock(Core(model))
    weights = {}
    stats = dict(selection=selection, nll={}, sha256={}, frobenius={})
    for arm, expected in [("sft", best["sha256"]), ("grpo", policy["sha256"])]:
        path = trained / arm
        if sha(path / "adapter_model.safetensors") != expected:
            raise ValueError("Checkpoint changed")
        adapters = load_adapter(path)
        if set(adapters) != {DEPTH - 1}:
            raise ValueError("Expected last-block training")
        target = adapters[DEPTH - 1]
        weights[arm] = {k: (b.double() @ a.double()) * scale for k, (a, b, scale) in target.items()}
        stats["sha256"][arm] = expected
        stats["nll"][arm] = evaluate(net, target, data["dev"])
    if not math.isclose(stats["nll"]["sft"], best["best_nll"], abs_tol=1e-5):
        raise ValueError("Failed to reproduce selected validation NLL")
    for key, update in weights["sft"].items():
        change = weights["grpo"][key] - update
        norm = change.norm().item()
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("No effective change")
        stats["frobenius"][key] = dict(
            base=net.w[key + ".weight"].double().norm().item(),
            sft_delta=update.norm().item(),
            grpo_minus_sft=norm,
        )
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("hidden", type=Path)
    cli.add_argument("trained", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    result = measure(args.model, args.hidden, args.trained)
    save_json(args.out, result)
    print(result["nll"])
