"""Train the last attention block against cached frozen features, with controlled ablations."""

import argparse
import json
from pathlib import Path
import math
import random
import shutil
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from portable import (
    Core,
    SEED,
    DEPTH,
    WEIGHT,
    S,
    REV,
    H,
    G,
    HD,
    rms,
    frequencies,
    rope,
    project,
    residual,
    sha,
    log,
)
from features import attend
from mining import fingerprint

MAIN = ("qv8", 8, 16, "qv", 3e-4)
CONDITIONS = [
    ("qv4", 4, 8, "qv", 3e-4),
    ("qv16", 16, 32, "qv", 3e-4),
    ("qkvo8", 8, 16, "qkvo", 3e-4),
    ("alpha8", 8, 8, "qv", 3e-4),
    ("lr1e4", 8, 16, "qv", 1e-4),
    MAIN,
]
STEPS = (32, 160, 320, 480, 640)


def save_json(path, body):
    p = path.with_suffix(".tmp")
    p.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    p.replace(path)


def create(w, r, alpha, targets):
    out = {}
    for m in targets:
        key = f"self_attn.{m}_proj"
        dim_in = w[key + ".weight"].shape[1]
        dim_out = w[key + ".weight"].shape[0]
        a = torch.empty((r, dim_in))
        # Equal initial matrices for all shared projections across target choices.
        torch.nn.init.kaiming_uniform_(
            a, a=math.sqrt(5), generator=torch.Generator().manual_seed(SEED + ord(m))
        )
        b = torch.zeros((dim_out, r))
        out[key] = (a.requires_grad_(), b.requires_grad_(), alpha / r)
    return out


def params(adapter):
    return [p for a, b, _ in adapter.values() for p in (a, b)]


def export(adapter, dest, stage):
    dest.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, (a, b, scale) in adapter.items():
        rank = a.size(0)
        prefix = f"{WEIGHT}{DEPTH - 1}.{key}."
        for letter, t in zip("AB", [a, b]):
            state[prefix + "lora_" + letter + ".weight"] = t.detach().contiguous()
    tmp = dest / "weights.pending"
    save_file(state, str(tmp), metadata={"format": "pt"})
    tmp.replace(dest / "adapter_model.safetensors")
    config = json.loads((S / "adapter_config.json").read_bytes())
    config.update(
        layers_to_transform=[DEPTH - 1],
        r=rank,
        lora_alpha=int(scale * rank),
        revision=REV,
        target_modules=sorted(k.split(".")[1] for k in adapter),
    )
    save_json(dest / "adapter_config.json", config)
    shutil.copyfile(S / "LICENSE", dest / "LICENSE")
    notice = (S / "Notice").read_text().split("\n\n")[0]
    (dest / "Notice").write_text(
        notice
        + "\n\nExperimental "
        + stage
        + " PEFT adapter. CodeContests+ research run, 14 December 2026.\n"
        "Only attention LoRA updates in block 35 are provided. No original Qwen weights are redistributed.\n"
        "Non-commercial research only. See LICENSE.\n"
    )
    return sha(dest / "adapter_model.safetensors")


def answer_hidden(w, adapter, batch):
    """Only final queries predicting target tokens need FFN and output logits."""
    lengths = [len(x) for x, labels in batch]
    sizes = [len(labels) for x, labels in batch]
    if not all(0 < k <= n for n, k in zip(lengths, sizes)):
        raise ValueError("Invalid response mask")
    x = torch.cat([v for v, _ in batch]).float()
    positions = torch.cat([torch.arange(n) for n in lengths])
    keep = torch.cat([torch.arange(n) >= n - size for n, size in zip(lengths, sizes)])
    cos, sin = frequencies(positions)
    z = rms(x, w["input_layernorm.weight"])
    q = project(z[keep], w, "self_attn.q_proj", adapter).view(-1, H, HD)
    q = rope(q, cos[keep], sin[keep])
    k = rope(project(z, w, "self_attn.k_proj", adapter).view(-1, G, HD), cos, sin)
    v = project(z, w, "self_attn.v_proj", adapter).view(-1, G, HD)
    outs = []
    for qi, ki, vi, n, count in zip(
        q.split(sizes), k.split(lengths), v.split(lengths), lengths, sizes, strict=True
    ):
        mask = torch.ones((count, n), dtype=torch.bool).tril(n - count)
        outs.append(attend(qi, ki, vi, mask))
    return residual(x[keep], w, torch.cat(outs), adapter)


class LastBlock:
    def __init__(self, core):
        self.w = core.block(DEPTH - 1)
        self.norm = core.norm
        self.out = core.emb.float()

    def logp(self, adapter, batch):
        x = rms(answer_hidden(self.w, adapter, batch), self.norm)
        labels = torch.tensor([v for _, ids in batch for v in ids])
        logits = F.linear(x, self.out)
        return -F.cross_entropy(logits, labels, reduction="none")


def cache(folder, *, layers=DEPTH - 1):
    manifest = json.loads((folder / "plan.json").read_bytes())
    if manifest["layers"] != layers:
        raise ValueError("Unexpected frozen depth")
    splits = {"train": [], "dev": []}
    ids = {"train": set(), "dev": set()}
    for record in manifest["tasks"]:
        name = record["name"]
        meta = json.loads((folder / (name + ".json")).read_bytes())
        if record["key"] != meta["key"] or meta.get("layers", DEPTH - 1) != layers:
            raise ValueError("Wrong feature file")
        hidden = load_file(folder / (name + ".safetensors"))["hidden"]
        for r in meta["examples"]:
            ids[r["role"]].add((r["task"], r["program"]))
            splits[r["role"]].append((hidden, r["path"], r["labels"]))
    if ids["train"] & ids["dev"] or {i for i, _ in ids["train"]} & {i for i, _ in ids["dev"]}:
        raise ValueError("Overlap")
    random.Random(SEED).shuffle(splits["train"])
    summary = {
        k: dict(
            pairs=len(v),
            tokens=sum(len(s[2]) for s in v),
            programs=len(ids[k]),
            tasks=len({i for i, _ in ids[k]}),
        )
        for k, v in splits.items()
    }
    return splits, summary, manifest["selection"]


def chunks(items, size=8, budget=288):
    for i in range(0, len(items), size):
        group = items[i : i + size]
        batch = []
        tokens = 0
        for hidden, path, labels in group:
            if tokens and tokens + len(labels) > budget:
                yield batch
                batch = []
                tokens = 0
            batch.append((hidden[path], labels))
            tokens += len(labels)
        if batch:
            yield batch


@torch.no_grad()
def evaluate(net, adapter, dev):
    total = n = 0
    for batch in chunks(dev):
        lp = net.logp(adapter, batch)
        total -= lp.sum().item()
        n += len(lp)
    return total / n


def train(net, data, out, condition):
    name, r, alpha, mods, lr = condition
    train, dev = data["train"], data["dev"]
    checkpoint = out / (name + ".json")
    if checkpoint.exists():
        rec = json.loads(checkpoint.read_text())
        if rec.get("completed") and rec["condition"] == list(condition):
            return rec
    adapter = create(net.w, r, alpha, mods)
    weights = params(adapter)
    opt = torch.optim.AdamW(weights, lr=lr, weight_decay=0)
    steps = 640 if condition == MAIN else 32
    if len(train) != 5120 or len(dev) != 80:
        raise ValueError("Expected the frozen split")
    rec = dict(condition=condition, trainable=sum(t.numel() for t in weights), history=[], validation=[])
    best = math.inf
    for step in range(1, steps + 1):
        group = train[8 * (step - 1) : 8 * step]
        count = sum(len(x[2]) for x in group)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for batch in chunks(group):
            value = -net.logp(adapter, batch).sum() / count
            value.backward()
            loss += value.item()
        grad = torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True).item()
        opt.step()
        rec["history"].append(dict(step=step, loss=loss, grad_norm=grad, tokens=count))
        if step == 1 and not all(b.detach().abs().sum() > 0 for _, b, _ in adapter.values()):
            raise ValueError("No LoRA update")
        if step % 20 == 0 or step == 1:
            log(name, step, round(loss, 4))
        if step in STEPS:
            nll = evaluate(net, adapter, dev)
            rec["validation"].append(dict(step=step, nll=nll))
            log(name, step, "NLL", round(nll, 5))
            if nll < best:
                best = nll
                rec.update(best_step=step, best_nll=nll)
                if condition == MAIN:
                    rec["sha256"] = export(adapter, out / "sft", "SFT")
            save_json(checkpoint, rec)
    rec["completed"] = True
    save_json(checkpoint, rec)
    return rec


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data, summary, selection = cache(args.folder)
    net = LastBlock(Core(args.model))
    base = evaluate(net, {}, data["dev"])
    report = dict(
        data=summary,
        selection=selection,
        torch=str(torch.__version__),
        base_nll=base,
        seed=SEED,
        conditions=[],
    )
    log("base NLL", base)
    for condition in CONDITIONS:
        rec = train(net, data, args.out, condition)
        report["conditions"].append(
            {k: v for k, v in rec.items() if k != "history"} | {"history_sha256": fingerprint(rec["history"])}
        )
        save_json(args.out / "sft_metrics.json", report)


if __name__ == "__main__":
    main()
