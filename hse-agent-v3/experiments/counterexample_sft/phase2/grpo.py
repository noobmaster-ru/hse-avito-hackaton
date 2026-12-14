"""One on-policy GRPO rollout and one pass over its groups. No execution of submissions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import torch
from safetensors.torch import load_file, save_file
from portable import Core, SEED, DEPTH, EOS, D, load_adapter, prefill, step, cache_map, log, sha
from fit import LastBlock, params, export, save_json
from mining import fingerprint
from replay import rows, HERE

K = 8
LIMIT = 8
EPS = 0.2
BETA = 0.04
LR = 5e-5


def reward(text, table):
    return table.get(text.removesuffix("\n"), -1)


def advantages(values):
    x = torch.tensor(values, dtype=torch.float32)
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-4)


def loss_terms(lp, old, adv):
    log_ratio = lp - old
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - EPS, 1 + EPS)
    # The sampled policy and frozen reference are the same SFT checkpoint.
    kl = (-log_ratio).expm1() + log_ratio
    objective = torch.minimum(ratio * adv, clipped * adv)
    return -objective + BETA * kl, kl, ratio.ne(clipped).float()


@torch.inference_mode()
def rollout(core, examples, sft, dest):
    folder = dest / "policy"
    order, lengths, split, by_arm = prefill(core, examples, {"sft": sft}, folder, capture=True)
    logits = load_file(folder / "logits.safetensors")["sft"].repeat_interleave(K, 0)
    caches = cache_map(folder, "sft", split)
    tail = [None] * DEPTH
    active = torch.arange(len(order) * K)
    rng = torch.Generator().manual_seed(SEED)
    ids = [[] for _ in active]
    old = [[] for _ in active]
    generated = torch.zeros(len(active), LIMIT - 1, D)
    for t in range(LIMIT):
        log("GRPO sampling", t + 1, "active", len(active))
        token = []
        prob = []
        for x in logits.split(64):
            p = x.log_softmax(-1)
            y = torch.multinomial(p.exp(), 1, generator=rng)
            token.append(y.squeeze(1))
            prob.append(p.gather(1, y).squeeze(1))
        token = torch.cat(token)
        for i, v, a in zip(active.tolist(), token.tolist(), torch.cat(prob).tolist(), strict=True):
            ids[i].append(v)
            old[i].append(a)
        keep = (token != EOS).nonzero().flatten()
        active = active[keep]
        del x, p, y
        if not len(active) or t + 1 == LIMIT:
            break

        def grab(x):
            generated[active, t] = x

        logits = step(
            core, token[keep], active // K, lengths, caches, tail, t, keep, by_arm["sft"], capture=grab
        )
    groups = []
    for parent, index in enumerate(order):
        row = examples[index]
        group = []
        for i in range(parent * K, (parent + 1) * K):
            text = core.tok.decode(ids[i][:-1] if ids[i][-1] == EOS else ids[i], skip_special_tokens=False)
            group.append(dict(tokens=ids[i], old=old[i], reward=reward(text, row["rewards"]), sample=i))
        groups.append(dict(source=index, task=row["task"], length=int(lengths[parent]), items=group))
    save_file({"generated": generated}, str(folder / "generated.safetensors"))
    save_json(
        folder / "rollout.json",
        dict(groups=groups, source=fingerprint(examples), base=sha(sft / "adapter_model.safetensors")),
    )


def optimize(core, data, sft, dest):
    folder = dest / "policy"
    records = json.loads((folder / "rollout.json").read_text())
    if records["source"] != fingerprint(data) or records["base"] != sha(sft / "adapter_model.safetensors"):
        raise ValueError("Stale rollout")
    net = LastBlock(core)
    adapter = load_adapter(sft)[DEPTH - 1]
    variables = params(adapter)
    for p in variables:
        p.requires_grad_(True)
    optim = torch.optim.AdamW(variables, lr=LR, weight_decay=0)
    prompt = load_file(folder / "prompt_hidden.safetensors")["hidden"]
    generated = load_file(folder / "generated.safetensors")["generated"]
    offset = 0
    rewards = Counter()
    active = []
    hits = 0
    counts = Counter()
    for group in records["groups"]:
        items = group["items"]
        xs = prompt[offset : offset + group["length"]]
        offset += group["length"]
        values = [e["reward"] for e in items]
        rewards.update(values)
        hits += int(1 in values)
        if len(set(values)) == 1:
            continue
        counts[group["task"]] += 1
        adv = advantages(values)
        active.append((xs, items, adv))
    if offset != len(prompt) or not active:
        raise ValueError("Invalid or uninformative rollout")
    random.Random(SEED).shuffle(active)
    report = dict(
        sft=records["base"],
        seed=SEED,
        prompts=len(records["groups"]),
        k=K,
        limit=LIMIT,
        rewards=dict(rewards),
        rollout_mean=sum(k * v for k, v in rewards.items()) / rewards.total(),
        rewarded_programs=hits,
        informative=len(active),
        by_task=dict(counts),
        epsilon=EPS,
        beta=BETA,
        lr=LR,
        updates=[],
    )
    for j in range(0, len(active), 4):
        optim.zero_grad(set_to_none=True)
        objective, divergence, clip = 0.0, 0.0, 0.0
        batch = active[j : j + 4]
        for xs, items, adv in batch:
            examples = [
                (torch.cat([xs, generated[rec["sample"], : len(rec["tokens"]) - 1]]), rec["tokens"])
                for rec in items
            ]
            sizes = [len(ids) for _, ids in examples]
            lp = net.logp(adapter, examples)
            old = torch.tensor([v for rec in items for v in rec["old"]])
            if j == 0:
                err = float((lp.detach() - old).abs().max())
                report["initial_max_logp_error"] = max(err, report.get("initial_max_logp_error", 0))
                if err > 0.05:
                    raise ValueError(f"Inconsistent on-policy log probabilities: {err}")
            expanded = adv.repeat_interleave(torch.tensor(sizes))
            losses, kl, clipped = loss_terms(lp, old, expanded)

            def avg(x):
                return torch.stack([p.mean() for p in x.split(sizes)]).mean() / len(batch)

            loss = avg(losses)
            objective += loss.item()
            divergence += avg(kl).item()
            clip += avg(clipped).item()
            loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(variables, 1.0, error_if_nonfinite=True).item()
        optim.step()
        report["updates"].append(
            dict(step=j // 4 + 1, loss=objective, kl=divergence, clip_fraction=clip, grad_norm=grad)
        )
        log("GRPO update", j // 4 + 1, "grad", round(grad, 5))
    if not any(r["grad_norm"] > 0 for r in report["updates"]):
        raise ValueError("No learning signal")
    report["sha256"] = export(adapter, dest / "grpo", "GRPO")
    if report["sha256"] == report["sft"]:
        raise ValueError("Unchanged weights")
    save_json(dest / "grpo_metrics.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    examples = rows(args.data / "grpo.jsonl")
    if fingerprint(examples) != json.loads((HERE / "dataset.json").read_text())["grpo"]["sha256"]:
        raise ValueError("Changed reward set")
    core = Core(args.model)
    sft = args.out / "sft"
    if not (args.out / "policy" / "rollout.json").exists():
        rollout(core, examples, sft, args.out)
    optimize(core, examples, sft, args.out)


if __name__ == "__main__":
    main()
