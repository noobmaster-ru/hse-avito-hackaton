"""CPU PyTorch implementation of this fixed Qwen2 checkpoint, for machines without CUDA.
Weights stay BF16 on disk. A block at a time runs in FP32, with a BF16 KV cache.
The only accepted pretrained files are the pinned official safetensors.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from replay import api, prepare, encoded, HERE

BASE = "Qwen/Qwen2.5-Coder-3B-Instruct"
REV = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
SUMS = (
    "5b684409377e037e5ed75d680a070126e841dab17e8cb9a818868deadf01ab39",
    "8bc5227aae6174eaf0b589fd4fbeb0de046a1fc951a67f2d2538acad811e1068",
)
D, H, G, HD, DEPTH, EOS = 2048, 16, 2, 128, 36, 151645
SEED = 20261208
WEIGHT = "base_model.model.model.layers."
S = HERE.parent / "study" / "adapter"
START = time.perf_counter()


def log(*args):
    print(round(time.perf_counter() - START, 1), "s", *args, flush=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def template(messages):
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected system and user")
    return (
        "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages)
        + "<|im_start|>assistant\n"
    )


def rms(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w


def rope(a, cos, sin):
    left, right = a.chunk(2, -1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def frequencies(pos):
    angle = pos[..., None, None].float() * (1.0 / 1000000.0 ** (torch.arange(0, HD, 2) / HD))
    return angle.cos(), angle.sin()


def project(x, w, key, adapter=None):
    y = F.linear(x, w[key + ".weight"], w.get(key + ".bias"))
    if adapter and key in adapter:
        a, b, scale = adapter[key]
        y = y + F.linear(F.linear(x, a), b) * scale
    return y


def qkv(x, w, freq, adapter=None):
    a = rms(x, w["input_layernorm.weight"])
    q, k, v = [project(a, w, "self_attn." + m + "_proj", adapter).unflatten(-1, (-1, HD)) for m in "qkv"]
    return rope(q, *freq), rope(k, *freq), v


def residual(x, w, y, adapter=None):
    x = x + project(y, w, "self_attn.o_proj", adapter)
    a = rms(x, w["post_attention_layernorm.weight"])
    return x + F.linear(
        F.silu(F.linear(a, w["mlp.gate_proj.weight"])) * F.linear(a, w["mlp.up_proj.weight"]),
        w["mlp.down_proj.weight"],
    )


def full(x, w, freq, adapter=None):
    q, k, v = qkv(x, w, freq, adapter)
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2).repeat_interleave(H // G, 1),
        v.transpose(1, 2).repeat_interleave(H // G, 1),
        is_causal=True,
    )
    return residual(x, w, y.transpose(1, 2).flatten(2), adapter), k, v


def load_adapter(path):
    cfg = json.loads((path / "adapter_config.json").read_text())
    weights = load_file(path / "adapter_model.safetensors")
    grouped = {}
    for name in weights:
        if not name.endswith(".lora_A.weight"):
            continue
        layer, key = name.removeprefix(WEIGHT).removesuffix(".lora_A.weight").split(".", 1)
        grouped.setdefault(int(layer), {})[key] = (
            weights[name].float(),
            weights[name.replace("lora_A", "lora_B")].float(),
            cfg["lora_alpha"] / cfg["r"],
        )
    if not grouped:
        raise ValueError("No compatible LoRA matrices")
    return grouped


class Core:
    def __init__(self, path):
        self.path = path
        if sha(path / "tokenizer.json") != "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539":
            raise ValueError("Wrong tokenizer")
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.weights = {}
        for i, expected in enumerate(SUMS, 1):
            p = path / f"model-{i:05d}-of-00002.safetensors"
            if sha(p) != expected:
                raise ValueError("Invalid weight bytes")
            with safe_open(str(p), framework="pt") as f:
                self.weights.update({k: f.get_tensor(k) for k in f.keys()})
        self.emb = self.weights["model.embed_tokens.weight"]
        self.norm = self.weights["model.norm.weight"].float()
        log("pinned weights ready", len(self.weights))

    def ids(self, messages):
        return self.tok.encode(template(messages), add_special_tokens=False).ids

    def block(self, i):
        prefix = f"model.layers.{i}."
        return {k[len(prefix) :]: v.float() for k, v in self.weights.items() if k.startswith(prefix)}

    def logits(self, x):
        a = rms(x, self.norm)
        return torch.cat([F.linear(a, t.float()) for t in self.emb.split(16384)], -1)


def groups(core, rs, size):
    ids = [core.ids(r["messages"]) for r in rs]
    if max(map(len, ids)) + 256 > 2048:
        raise ValueError("Prompt exceeds budget")
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    lengths = torch.tensor([len(ids[i]) for i in order])
    xs = []
    for i in range(0, len(order), size):
        batch = [ids[j] for j in order[i : i + size]]
        xs.append(torch.nn.utils.rnn.pad_sequence([torch.tensor(q) for q in batch], batch_first=True))
    return order, lengths, xs


@torch.inference_mode()
def prefill(core, rs, arms, folder, *, capture=False):
    # Share computation until the first LoRA layer. Save prompt KV once per problem solution.
    order, lengths, ids = groups(core, rs, 6)
    adapters = {name: load_adapter(path) for name, path in arms.items() if path is not None}
    split = min([k for arm in adapters.values() for k in arm] + [DEPTH])
    folder.mkdir(exist_ok=True, parents=True)
    common = [core.emb[i].float() for i in ids]
    freqs = [frequencies(torch.arange(batch.size(1))) for batch in ids]

    def layers(xs, model, begin, end, adapter):
        for i in range(begin, end):
            w = core.block(i)
            kv = []
            offset = 0
            for b, x in enumerate(xs):
                xs[b], k, v = full(x, w, freqs[b], adapter.get(i))
                for j in range(len(x)):
                    n = lengths[offset + j].item()
                    item = torch.stack([k[j, :n], v[j, :n]], 1)
                    kv.append(item if capture and i == DEPTH - 1 else item.bfloat16())
                offset += len(x)
            save_file({"kv": torch.cat(kv)}, str(folder / f"{model}-{i}.safetensors"))
            del w, kv, x, k, v
            log(model, "prefill", i + 1, tuple(xs[-1].shape))
        return xs

    common = layers(common, "shared", 0, split, {})
    if capture:
        if split != DEPTH - 1:
            raise ValueError("This capture requires last-block adapters only")
        states = torch.cat([x[: lengths[i]] for i, x in enumerate(v for batch in common for v in batch)])
        save_file({"hidden": states}, str(folder / "prompt_hidden.safetensors"))
        del states
    out = {}
    for name in arms:
        xs = layers(common.copy(), name, split, DEPTH, adapters.get(name, {}))
        ends = torch.cat(
            [v[torch.arange(len(v)), lengths[6 * b : 6 * b + len(v)] - 1] for b, v in enumerate(xs)]
        )
        out[name] = core.logits(ends)
        del xs
    save_file(out, str(folder / "logits.safetensors"))
    return order, lengths, split, adapters


def cache_map(folder, name, split):
    return [
        load_file(folder / f"{'shared' if i < split else name}-{i}.safetensors")["kv"] for i in range(DEPTH)
    ]


def step(core, token, parents, lengths, caches, tail, t, previous, adapter, *, capture=None):
    # GQA folds the eight query heads in each group into the SDPA query dimension.
    x = core.emb[token].float()
    lens = lengths[parents]
    # All attempts for one prompt are adjacent. Each group shares the prefix
    # and is strictly masked off from other continuations, including siblings.
    offsets = (lengths.cumsum(0) - lengths).tolist()
    parent_ids, counts = torch.unique_consecutive(parents, return_counts=True)
    layout = []
    left = 0
    for parent, c in zip(parent_ids.tolist(), counts.tolist()):
        width = int(lengths[parent])
        mask = F.pad(torch.eye(c, dtype=torch.bool).repeat_interleave(t + 1, 1), (width, 0), value=True)
        layout.append(
            (slice(left, left + c), slice(offsets[parent], offsets[parent] + width), mask[:, None, None, :])
        )
        left += c
    freq = frequencies(lens + t)
    for i in range(DEPTH):
        w = core.block(i)
        q, k, v = qkv(x, w, freq, adapter.get(i))
        if i == DEPTH - 1 and capture is not None:
            capture(x)
        new = torch.stack((k, v), 1).to(caches[i].dtype).unsqueeze(1)
        if t:
            new = torch.cat((tail[i].index_select(0, previous), new), dim=1)
        tail[i] = new
        parts = []
        for active, prefix, valid in layout:
            past = torch.cat((caches[i][prefix], new[active].flatten(0, 1)), 0).float()
            keys, vals = past.unbind(1)
            y = F.scaled_dot_product_attention(
                q[active].view(-1, G, H // G, HD),
                keys.transpose(0, 1)[None].expand(len(q[active]), -1, -1, -1),
                vals.transpose(0, 1)[None].expand(len(q[active]), -1, -1, -1),
                attn_mask=valid,
            )
            parts.append(y.reshape(-1, D))
        x = residual(x, w, torch.cat(parts), adapter.get(i))
        del w
    return core.logits(x)


def draw(logits, quantiles, temperature=0.7, top_p=0.95):
    probs = (logits / temperature).softmax(-1)
    # Exact nucleus. Expand the partial sort if the requested mass is missing.
    k = 128
    while True:
        values, indices = probs.topk(k)
        cdf = values.cumsum(-1)
        if k == probs.size(-1) or bool((cdf[:, -1] >= top_p).all()):
            break
        k = min(probs.size(-1), k * 8)
    last = (cdf < top_p).sum(-1, keepdim=True).clamp_max(k - 1)
    j = torch.searchsorted(cdf, (cdf.gather(1, last) * quantiles[:, None]).contiguous(), right=True)
    return indices.gather(1, torch.minimum(j, last)).squeeze(1)


@torch.inference_mode()
def decode(core, rs, name, folder, order, lengths, split, adapters):
    logits = load_file(folder / "logits.safetensors")[name].repeat_interleave(5, 0)
    pairs = [rs[i]["pair_id"] for i in order for _ in range(5)]
    seeds = [api.attempt_seed(key, i % 5 + 1) for i, key in enumerate(pairs)]
    u = torch.stack([torch.rand(256, generator=torch.Generator().manual_seed(s)) for s in seeds])
    seqs = [[] for _ in seeds]
    caches = cache_map(folder, name, split)
    tail = [None] * DEPTH
    active = torch.arange(len(seeds))
    for t in range(256):
        token = draw(logits, u[active, t])
        for i, v in zip(active.tolist(), token.tolist()):
            seqs[i].append(v)
        keep = (token != EOS).nonzero().flatten()
        active = active[keep]
        if t % 5 == 0:
            log(name, "decode", t + 1, "active", len(active))
        if not len(active) or t == 255:
            break
        logits = step(core, token[keep], active // 5, lengths, caches, tail, t, keep, adapters.get(name, {}))
    results = []
    for i, tokens in enumerate(seqs):
        eos = tokens[-1] == EOS
        if eos:
            tokens = tokens[:-1]
        text = core.tok.decode(tokens, skip_special_tokens=False)
        results.append(
            dict(
                pair_id=pairs[i],
                attempt=i % 5 + 1,
                seed=seeds[i],
                model=name,
                stdin=text,
                tokens=len(tokens),
                eos=eos,
            )
        )
    return results


def run(core, root, out, arms):
    prompts = prepare(root)[2]
    rs = sum(prompts.values(), [])
    folder = out / "cache"
    plan = prefill(core, rs, arms, folder)
    for name, path in arms.items():
        answers = decode(core, rs, name, folder, *plan)
        save_answers(out, prompts, answers, name, path, len(rs))


def save_answers(out, prompts, answers, name, path, batch, mode="sorted nucleus inverse CDF CPU"):
    for ds, queries in prompts.items():
        dest = out / "samples" / ds
        dest.mkdir(exist_ok=True, parents=True)
        protocol = dict(
            base=BASE,
            revision=REV,
            prompt_version="v2",
            pairs_sha256=hashlib.sha256(encoded(queries)).hexdigest(),
            generation=api.GEN,
            seed=SEED,
            quantization="BF16 weights, FP32 CPU calculations, BF16 KV",
            sampler=mode,
            torch=str(torch.__version__),
            batch=batch,
        )
        digest = api.fingerprint(protocol)
        meta = dict(
            model=name,
            protocol_sha256=digest,
            protocol=protocol,
            adapter_sha256=sha(path / "adapter_model.safetensors") if path else None,
        )
        ids = {r["pair_id"] for r in queries}
        sub = [dict(r, protocol_sha256=digest) for r in answers if r["pair_id"] in ids]
        if len(sub) != 5 * len(queries):
            raise ValueError("Missing attempts")
        (dest / (name + ".jsonl")).write_bytes(encoded(sub))
        (dest / (name + ".jsonl.meta.json")).write_text(json.dumps(meta))
        log(ds, name, len(sub), "complete", sum(r["eos"] for r in sub))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("verified", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--trained", type=Path)
    args = cli.parse_args()
    arms = (
        {"sft": args.trained / "sft", "grpo": args.trained / "grpo"}
        if args.trained
        else {"base": None, "adapter": S}
    )
    run(Core(args.model), args.verified, args.out, arms)
