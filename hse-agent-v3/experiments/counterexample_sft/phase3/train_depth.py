"""Matched one- and three-block LoRA on the existing frozen train/dev splits. No test access."""

from pathlib import Path
import argparse
import json
import math
import shutil
import sys
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "phase2"
sys.path.insert(0, str(OLD))
from portable import Core, WEIGHT, S, REV, SEED, frequencies, log, qkv, residual, sha, load_adapter  # noqa: E402
from features import select, layout, groups, tree, attend  # noqa: E402
from fit import LastBlock, STEPS, create, params, save_json, cache  # noqa: E402
from mining import fingerprint  # noqa: E402

ARMS = {"one": (35,), "three": (33, 34, 35)}
RANK = 8
ALPHA = 16
LR = 3e-4
BATCH = 8
FROZEN = 33


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def cpu_save(tensors, path):
    tmp = path.with_suffix(".pending")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    tmp.replace(path)


@torch.no_grad()
def for_control(core, data, src, dest):
    """Continue the common BF16 boundary through two frozen blocks. No extra rounding."""
    plan = read(src / "plan.json")
    selected = select(core.tok, data)
    require(fingerprint(selected) == plan["selection"] and plan["layers"] == 33, "Feature provenance")
    batches = list(groups(selected).values())
    dest.mkdir(exist_ok=True, parents=True)
    layers = [core.block(i) for i in [33, 34]]
    for j, (batch, row) in enumerate(zip(batches, plan["tasks"], strict=True), 1):
        key = row["name"]
        meta = read(src / (key + ".json"))
        require(
            meta["layers"] == 33 and row["key"] == meta["key"] == fingerprint(batch), "Wrong feature depth"
        )
        path = dest / (key + ".safetensors")
        side = dest / (key + ".json")
        if path.exists() and side.exists():
            require(read(side) == dict(meta, layers=35, from_bf16=33), "Control features changed")
            continue
        x = load_file(src / (key + ".safetensors"))["hidden"].float()
        structure = layout(batch)
        require(structure["examples"] == meta["examples"], "Path mismatch")
        freq = frequencies(structure["positions"])
        for w in layers:
            x = tree(x, w, structure, freq)
        require(torch.isfinite(x).all(), "Bad activations")
        cpu_save({"hidden": x}, path)
        save_json(side, dict(meta, layers=35, from_bf16=33))
        if j % 10 == 0 or j == len(batches):
            log("control features", j, "/", len(batches))
    save_json(dest / "plan.json", dict(plan, layers=35, from_bf16=33))


def preceding(batch, weights, adapters):
    """Causal attention within each example. No padding or cross-example access."""
    if not weights:
        return batch
    lengths = [len(x) for x, _ in batch]
    x = torch.cat([v for v, _ in batch]).float()
    freq = frequencies(torch.cat([torch.arange(n) for n in lengths]))
    for i, w in weights.items():
        adapter = adapters.get(i)
        q, k, v = qkv(x, w, freq, adapter)
        heads = [
            attend(qj, kj, vj)
            for qj, kj, vj in zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True)
        ]
        x = residual(x, w, torch.cat(heads), adapter)
    return [(v, row[1]) for v, row in zip(x.split(lengths), batch, strict=True)]


class Model:
    def __init__(self, core, arm):
        self.last = LastBlock(core)
        self.weights = {i: core.block(i) for i in ARMS[arm] if i != 35}

    def fresh(self):
        return {i: create(w, RANK, ALPHA, "qkvo") for i, w in {**self.weights, 35: self.last.w}.items()}

    def logp(self, adapters, batch):
        return self.last.logp(adapters.get(35, {}), preceding(batch, self.weights, adapters))


def tensors(adapters):
    return [p for i in sorted(adapters) for p in params(adapters[i])]


def microbatches(items, wide):
    # The denominator belongs to the whole 8-example update, including the final sub-batch.
    active = []
    n = m = 0
    for hidden, path, labels in items:
        if active and ((wide and n + len(path) > 1872) or m + len(labels) > 240):
            yield active
            active = []
            n = m = 0
        active.append((hidden[path], labels))
        m += len(labels)
        n += len(path)
    if active:
        yield active


@torch.no_grad()
def validation(net, adapters, dev):
    total = 0.0
    n = 0
    for batch in microbatches(dev, True):
        lp = net.logp(adapters, batch)
        total -= lp.sum().item()
        n += len(lp)
    require(math.isfinite(total) and n == 1489, "Unexpected validation")
    return total / n


def export(adapters, dest, arm, step):
    dest.mkdir(exist_ok=True, parents=True)
    state = {}
    for i, updates in adapters.items():
        for key, (a, b, scale) in updates.items():
            require(scale == ALPHA / RANK, "Wrong scale")
            for letter, t in zip("AB", (a, b), strict=True):
                state[f"{WEIGHT}{i}.{key}.lora_{letter}.weight"] = t.detach().contiguous()
    path = dest / "adapter_model.safetensors"
    cpu_save(state, path)
    cfg = read(S / "adapter_config.json")
    cfg.update(
        layers_to_transform=list(ARMS[arm]),
        r=RANK,
        lora_alpha=ALPHA,
        revision=REV,
        target_modules=["k_proj", "o_proj", "q_proj", "v_proj"],
    )
    save_json(dest / "adapter_config.json", cfg)
    shutil.copyfile(S / "LICENSE", dest / "LICENSE")
    notice = (S / "Notice").read_text().split("\n\n")[0]
    (dest / "Notice").write_text(
        notice + "\n\nExperimental QKVO LoRA for CodeContests+ research, 14 December 2026.\n"
        f"Layers {list(ARMS[arm])}, training step {step}. No original Qwen weights are included.\n"
        "Non-commercial research only. See LICENSE.\n"
    )
    return sha(path)


def backup(folder, variables, optimizer, report):
    folder.mkdir(exist_ok=True, parents=True)
    state = {"progress": torch.tensor(list(json.dumps(report, allow_nan=False).encode()), dtype=torch.uint8)}
    for j, p in enumerate(variables):
        state[f"param{j}"] = p.detach()
        for key in ("step", "exp_avg", "exp_avg_sq"):
            state[f"{key}{j}"] = optimizer.state[p][key]
    cpu_save(state, folder / "progress.safetensors")


def reload_progress(file, variables, opt, signature):
    state = load_file(file)
    report = json.loads(bytes(state["progress"].tolist()))
    require(report["signature"] == signature, "Resume conditions changed")
    with torch.no_grad():
        for j, p in enumerate(variables):
            p.copy_(state[f"param{j}"])
            opt.state[p] = {key: state[f"{key}{j}"] for key in ("step", "exp_avg", "exp_avg_sq")}
            require(int(opt.state[p]["step"]) == len(report["history"]), "Wrong optimizer step")
    return report


def run(core, folder, output, arm):
    root = output / arm
    root.mkdir(exist_ok=True, parents=True)
    data, summary, selection = cache(folder, layers=ARMS[arm][0])
    reference = read(OLD / "results/sft_metrics.json")
    require(selection == reference["selection"] and summary == reference["data"], "Training pairs changed")
    if arm == "one":
        require(read(folder / "plan.json")["from_bf16"] == 33, "Unmatched control")
    net = Model(core, arm)
    adapters = net.fresh()
    variables = tensors(adapters)
    cfg = dict(
        arm=arm,
        layers=ARMS[arm],
        seed=SEED,
        selection=selection,
        summary=summary,
        r=RANK,
        alpha=ALPHA,
        lr=LR,
        batch=BATCH,
        revision=REV,
        trainable=sum(x.numel() for x in variables),
        torch=str(torch.__version__),
        frozen_bf16=FROZEN,
    )
    signature = fingerprint(cfg)
    checkpoint = root / "progress.safetensors"
    opt = torch.optim.AdamW(variables, lr=LR, weight_decay=0)
    if checkpoint.exists():
        report = reload_progress(checkpoint, variables, opt, signature)
        log(arm, "resume", len(report["history"]))
    else:
        nll = validation(net, adapters, data["dev"])
        report = dict(config=cfg, signature=signature, history=[], validation=[], initial_nll=nll)
        log(arm, "initial NLL", nll)
    prior = read(OLD / "results/qv8.json")["history"]
    for s in range(len(report["history"]) + 1, 641):
        group = data["train"][(s - 1) * BATCH : s * BATCH]
        denominator = sum(len(example[2]) for example in group)
        require(denominator == prior[s - 1]["tokens"], "Minibatch mismatch")
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for batch in microbatches(group, arm == "three"):
            value = -net.logp(adapters, batch).sum() / denominator
            value.backward()
            loss += value.item()
        grad = torch.nn.utils.clip_grad_norm_(variables, 1.0, error_if_nonfinite=True).item()
        opt.step()
        if s == 1:
            require(
                all(b.detach().abs().sum() > 0 for layer in adapters.values() for _, b, _ in layer.values()),
                "Missing LoRA gradients",
            )
        report["history"].append(dict(step=s, loss=loss, tokens=denominator, grad_norm=grad))
        if s % 10 == 0 or s == 1:
            log(arm, "step", s, "loss", round(loss, 5), "grad", round(grad, 5))
        if s in STEPS:
            nll = validation(net, adapters, data["dev"])
            record = dict(step=s, nll=nll)
            report["validation"].append(record)
            if nll < report.get("best_nll", math.inf):
                report.update(best_nll=nll, best_step=s, sha256=export(adapters, root / "best", arm, s))
            log(arm, "step", s, "NLL", nll, "selected", report["best_step"])
        if s % 10 == 0 or s in STEPS:
            backup(root, variables, opt, report)
            save_json(root / "history.json", report)
    report["last_sha256"] = export(adapters, root / "last", arm, 640)
    best = load_adapter(root / "best")
    require(sha(root / "best/adapter_model.safetensors") == report["sha256"], "Wrong checkpoint")
    report["reloaded_nll"] = validation(net, best, data["dev"])
    require(abs(report["reloaded_nll"] - report["best_nll"]) < 1e-5, "Checkpoint NLL changed")
    report["norms"] = {
        str(i): {key: float((b.double() @ a.double()).norm() * scale) for key, (a, b, scale) in uv.items()}
        for i, uv in best.items()
    }
    require(
        all(x > 0 and math.isfinite(x) for layer in report["norms"].values() for x in layer.values()),
        "Missing update",
    )
    report["complete"] = True
    save_json(root / "history.json", report)
    log(arm, "verified", report["best_step"], report["reloaded_nll"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--arm", choices=list(ARMS), required=True)
    args = cli.parse_args()
    require((HERE / "frozen.json").is_file(), "Freeze the new cohort first")
    core = Core(args.model)
    folder = args.work / "hidden33"
    if args.arm == "one":
        dest = args.work / "control35"
        for_control(core, args.data, folder, dest)
        folder = dest
    run(core, folder, args.work / "trained", args.arm)
