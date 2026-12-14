"""Run several adapters and an optional base in one weight pass. The model verifies every speculative token."""

from pathlib import Path
import argparse
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from portable import (
    Core,
    DEPTH,
    EOS,
    D,
    H,
    G,
    HD,
    draw,
    prefill,
    cache_map,
    qkv,
    residual,
    frequencies,
    save_answers,
    log,
)
from replay import prepare, api
from fit import save_json


def speculate(ids, limit=12):
    """Continue only a recurring suffix of the same sample, never a reference solution or test."""
    limit = min(limit, 255 - len(ids))
    if limit <= 0:
        return []
    for span in range(min(16, len(ids) - 1), 0, -1):
        for i in range(len(ids) - span - 1, -1, -1):
            if ids[i : i + span] == ids[-span:]:
                motif = ids[i + span :]
                return (motif * (1 + limit // len(motif)))[:limit]
    return []


def accept(proposal, actual):
    if len(actual) != len(proposal) + 1:
        raise ValueError("Missing predicted suffix")
    for j, draft in enumerate(proposal):
        if actual[j] != draft or actual[j] == EOS:
            return actual[: j + 1]
    return actual


def branch(q, kv):
    n = len(q)
    k, v = kv.float().unbind(1)
    grouped = q.view(n, G, H // G, HD).transpose(0, 1).reshape(1, G, n * (H // G), HD)
    mask = None
    if n > 1:
        mask = torch.ones(n, len(k), dtype=torch.bool).tril(len(k) - n).repeat_interleave(H // G, 0)
    y = F.scaled_dot_product_attention(
        grouped, k.transpose(0, 1)[None], v.transpose(0, 1)[None], attn_mask=mask
    )
    return y.view(G, n, H // G, HD).transpose(0, 1).reshape(n, D)


def token_batch(core, xs, layer, caches, adapters):
    w = core.block(layer)
    for state in xs:
        x = state["hidden"]
        adapter = adapters.get(state["arm"], {}).get(layer)
        q, k, v = qkv(x, w, state["freq"], adapter)
        kv = torch.stack((k, v), 1).bfloat16()
        output = []
        for item, idx, span in state["items"]:
            current = kv[idx]
            if layer in item["past"]:
                current = torch.cat([item["past"][layer], current])
            item["past"][layer] = current
            context = caches[state["arm"]][layer][span]
            output.append(branch(q[idx], torch.cat((context, current))))
        state["hidden"] = residual(x, w, torch.cat(output), adapter)


def setup(core, live, sizes, offsets, arms):
    states = []
    for arm in arms:
        subset = [item for item in live if item["arm"] == arm]
        if not subset:
            continue
        pos = []
        tokens = []
        entries = []
        for item in subset:
            parent = item["parent"]
            n = sizes[parent]
            guess = speculate(item["ids"]) if len(live) <= 96 else []
            item["proposal"] = guess
            start = len(tokens)
            tokens.extend([item["ids"][-1]] + guess)
            base = n + len(item["ids"]) - 1
            pos.extend(range(base, base + 1 + len(guess)))
            entries.append((item, slice(start, len(tokens)), slice(offsets[parent], offsets[parent] + n)))
        states.append(
            dict(hidden=core.emb[tokens].float(), freq=frequencies(torch.tensor(pos)), arm=arm, items=entries)
        )
    return states


@torch.inference_mode()
def paired(core, rs, arms, folder, *, checkpoint=None):
    if checkpoint is None:
        order, lengths, split, adapters = prefill(core, rs, arms, folder)
    else:
        order, lengths, split, adapters = checkpoint.prepare(core, rs, arms, folder)
    sizes = lengths.tolist()
    offsets = (lengths.cumsum(0) - lengths).tolist()
    caches = {a: cache_map(folder, a, split) for a in arms}
    first = load_file(folder / "logits.safetensors")
    slots = []
    for arm in arms:
        group = []
        for parent, i in enumerate(order):
            for attempt in range(1, 6):
                key = rs[i]["pair_id"]
                seed = api.attempt_seed(key, attempt)
                u = torch.rand(256, generator=torch.Generator().manual_seed(seed))
                group.append(
                    dict(
                        arm=arm, pair_id=key, attempt=attempt, parent=parent, seed=seed, u=u, ids=[], past={}
                    )
                )
        start_tokens = draw(first[arm].repeat_interleave(5, 0), torch.stack([r["u"][0] for r in group]))
        for item, y in zip(group, start_tokens.tolist()):
            item["ids"].append(y)
        slots.extend(group)
    iteration = checkpoint.restore(slots) if checkpoint else 0
    while True:
        live = [r for r in slots if len(r["ids"]) < 256 and r["ids"][-1] != EOS]
        if not live:
            break
        iteration += 1
        states = setup(core, live, sizes, offsets, arms)
        for layer in range(DEPTH):
            token_batch(core, states, layer, caches, adapters)
        for state in states:
            u = torch.cat(
                [r["u"][len(r["ids"]) : len(r["ids"]) + idx.stop - idx.start] for r, idx, _ in state["items"]]
            )
            actual = []
            offset = 0
            for x in state["hidden"].split(128):
                actual.extend(draw(core.logits(x), u[offset : offset + len(x)]).tolist())
                offset += len(x)
            for item, idx, _ in state["items"]:
                item["ids"].extend(accept(item.pop("proposal"), actual[idx]))
                length = len(item["ids"]) - 1
                if length >= 255 or item["ids"][-1] == EOS:
                    item["past"].clear()
                else:
                    for layer, old in item["past"].items():
                        item["past"][layer] = old[:length]
        if checkpoint and iteration % 10 == 0:
            checkpoint.save(slots, iteration)
        if iteration == 1 or iteration % 5 == 0:
            log(
                iteration,
                "passes, active before step",
                len(live),
                "max length",
                max(len(it["ids"]) for it in slots),
            )
    results = {}
    for arm in arms:
        out = []
        for item in slots:
            if item["arm"] != arm:
                continue
            eos = item["ids"][-1] == EOS
            ids = item["ids"][:-1] if eos else item["ids"]
            text = core.tok.decode(ids, skip_special_tokens=False)
            out.append(
                dict(
                    pair_id=item["pair_id"],
                    attempt=item["attempt"],
                    seed=item["seed"],
                    model=arm,
                    stdin=text,
                    tokens=len(ids),
                    eos=eos,
                )
            )
        results[arm] = out
    return results


def run(core, root, out, trained):
    from harness.student import direct_messages
    from tests.test_student import VARIANT, STATEMENT

    prompts = prepare(root)[2]
    arms = {arm: trained / arm for arm in ("sft", "grpo")}
    synthetic = dict(pair_id="synthetic/letters", messages=direct_messages(STATEMENT.decode(), VARIANT))
    rs = sum(prompts.values(), []) + [synthetic]
    samples = paired(core, rs, arms, out / "cache")
    for arm, path in arms.items():
        save_answers(
            out, prompts, samples[arm], arm, path, len(rs), "CPU sorted nucleus, verified suffix proposals"
        )
        control = [r for r in samples[arm] if r["pair_id"] == synthetic["pair_id"]]
        save_json(out / (arm + "_letters.json"), control)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("verified", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("trained", type=Path)
    args = cli.parse_args()
    run(Core(args.model), args.verified, args.out, args.trained)
