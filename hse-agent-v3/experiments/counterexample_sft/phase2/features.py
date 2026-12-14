"""Share frozen prefix work across solutions and labels without sharing any future tokens."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import os
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from portable import Core, template, frequencies, qkv, residual, DEPTH, H, G, EOS, log
from mining import fingerprint
from replay import rows


def select(tok, folder, train_count=5120, dev_per_task=8):
    result = []
    for role in ["dev", "train"]:
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows(folder / (role + ".jsonl")):
            prefix = tok.encode(template(r["messages"][:2]), add_special_tokens=False).ids
            x = r["messages"][-1]["content"]
            y = tok.encode(x, add_special_tokens=False).ids
            if len(y) > 256 or len(prefix) + len(y) >= 2048 or tok.decode(y, skip_special_tokens=False) != x:
                continue
            groups[r["task"]][r["program"]].append(
                dict(role=role, task=r["task"], program=r["program"], case=r["test"], prefix=prefix, y=y)
            )
        ordered = {}
        for i, programs in groups.items():
            shared = len(os.path.commonprefix([p[0]["prefix"] for p in programs.values()]))

            def cost(variants):
                # Prefer compact examples per task when paying for a frozen prefix just once.
                return (
                    (len(variants[0]["prefix"]) - shared + sum(len(v["y"]) for v in variants))
                    / len(variants),
                    variants[0]["program"],
                )

            order = sorted(programs.values(), key=cost if role == "train" else fingerprint)
            ordered[i] = [r for p in order for r in p]
        size = train_count if role == "train" else dev_per_task * len(groups)
        candidates = []
        for i, items in ordered.items():
            for j, item in enumerate(items):
                candidates.append((j, i, item))
        if role == "train" and len(candidates) < size:
            raise ValueError("Too few train rows")
        result.extend(t[2] for t in sorted(candidates)[:size])
    return result


def layout(batch):
    """Flat token tree. Each solution attends to the shared statement and its own causal path."""
    prefix = os.path.commonprefix([v["prefix"] for v in batch])
    prefix = prefix[: min(len(v["prefix"]) - 1 for v in batch)]
    n = len(prefix)
    tokens = list(prefix)
    positions = list(range(n))
    slices = []
    examples = []
    by_id = defaultdict(list)
    for r in batch:
        by_id[r["program"]].append(r)
    for variants in by_id.values():
        start = len(tokens)
        payload = variants[0]["prefix"][n:]
        tokens.extend(payload)
        positions.extend(range(n, n + len(payload)))
        body = list(range(n)) + list(range(start, len(tokens)))
        cut = len(tokens)
        total = len(payload) + sum(len(r["y"]) for r in variants)
        mask = torch.zeros(total, n + total, dtype=torch.bool)
        mask[: len(payload), : len(body)] = torch.ones(len(payload), len(body), dtype=torch.bool).tril(n)
        row = len(payload)
        for r in variants:
            if r["prefix"] != prefix + payload:
                raise ValueError("Different program for repeated label")
            y = r["y"]
            mask[row : row + len(y), : len(body)] = True
            mask[row : row + len(y), n + row : n + row + len(y)] = torch.ones(
                (len(y), len(y)), dtype=torch.bool
            ).tril()
            row += len(y)
            path = body + list(range(len(tokens), len(tokens) + len(y)))
            tokens.extend(y)
            positions.extend(range(len(body), len(body) + len(y)))
            examples.append(
                {k: r[k] for k in ("task", "role", "program", "case")} | dict(path=path, labels=y + [EOS])
            )
        if cut <= start:
            raise ValueError("Empty branch")
        slices.append((start, len(tokens), mask))
    return dict(
        ids=torch.tensor(tokens), positions=torch.tensor(positions), n=n, slices=slices, examples=examples
    )


def attend(q, k, v, mask=None):
    a = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).repeat_interleave(H // G, 0).unsqueeze(0),
        v.transpose(0, 1).repeat_interleave(H // G, 0).unsqueeze(0),
        attn_mask=mask,
        is_causal=mask is None,
    )
    return a.squeeze(0).transpose(0, 1).flatten(1)


def tree(x, w, plan, freq):
    q, k, v = qkv(x, w, freq)
    n = plan["n"]
    parts = [attend(q[:n], k[:n], v[:n])] if n else []
    for left, right, mask in plan["slices"]:
        parts.append(
            attend(q[left:right], torch.cat((k[:n], k[left:right])), torch.cat((v[:n], v[left:right])), mask)
        )
    return residual(x, w, torch.cat(parts))


def groups(selected):
    by_task = defaultdict(list)
    for r in selected:
        by_task[r["task"]].append(r)
    return by_task


@torch.inference_mode()
def freeze(core, selected, dest, *, layers=DEPTH - 1):
    if not 0 < layers < DEPTH:
        raise ValueError("Invalid number of frozen layers")
    dest.mkdir(exist_ok=True, parents=True)
    by_task = groups(selected)
    total = 0
    pending = []
    manifest = dict(rows=len(selected), selection=fingerprint(selected), layers=layers, tasks=[])
    for i, batch in by_task.items():
        key = fingerprint(batch)
        name = str(i) + "-" + key[:12]
        file = dest / (name + ".safetensors")
        side = dest / (name + ".json")
        plan = layout(batch)
        total += len(plan["ids"])
        manifest["tasks"].append(dict(name=name, key=key, rows=len(batch), tokens=len(plan["ids"])))
        if file.exists() and side.exists():
            stored = json.loads(side.read_text())
            if stored["key"] != key or stored.get("layers", DEPTH - 1) != layers:
                raise ValueError("Stale features")
            continue
        pending.append((i, file, side, key, plan))
    log("rows", len(selected), "tokens after exact prefix sharing", total, "pending tasks", len(pending))
    while pending:
        batch = []
        size = 0
        while pending and (size < 6500 or not batch):
            rec = pending.pop(0)
            batch.append(rec)
            size += len(rec[-1]["ids"])
        xs = [core.emb[rec[-1]["ids"]].float() for rec in batch]
        freq = [frequencies(rec[-1]["positions"]) for rec in batch]
        for j in range(layers):
            w = core.block(j)
            xs = [tree(x, w, r[-1], fr) for x, r, fr in zip(xs, batch, freq, strict=True)]
            del w
            if j in (0, 16):
                log("block", j + 1, "batch tokens", size)
        for x, (i, file, side, key, plan) in zip(xs, batch, strict=True):
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite frozen features")
            tmp = file.with_suffix(".tmp")
            save_file({"hidden": x.bfloat16()}, str(tmp))
            tmp.replace(file)
            side.write_text(json.dumps(dict(key=key, layers=layers, examples=plan["examples"])))
        log("cache saved", len(by_task) - len(pending), "/", len(by_task), "tasks")
    (dest / "plan.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--count", type=int, default=5120)
    cli.add_argument("--layers", type=int, default=DEPTH - 1)
    cli.add_argument("--inspect", action="store_true")
    args = cli.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    selected = select(tok, args.folder, args.count)
    if args.inspect:
        print(
            len(selected),
            sum(len(layout(g)["ids"]) for g in groups(selected).values()),
            sum(len(r["y"]) + 1 for r in selected),
        )
    else:
        freeze(Core(args.model), selected, args.out, layers=args.layers)
