"""Collect paired attempts from the frozen cohort, with private restartable KV caches."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from cohort import ROOT, check, fingerprint, read, save
from paired_decode import paired
from portable import Core, DEPTH, EOS, log, groups, prefill, load_adapter
from assess import protocol, model_paths, validate


def active(slots):
    return [r for r in slots if len(r["ids"]) < 256 and r["ids"][-1] != EOS]


class Checkpoint:
    def __init__(self, path, meta):
        self.path = path
        self.signature = fingerprint(meta)
        self.progress = path / "progress.safetensors"

    def prepare(self, core, rs, arms, folder):
        check(folder == self.path, "Unexpected cache path")
        record = folder / "prefix.json"
        if not record.exists():
            check(not self.progress.exists(), "Missing prefix snapshot")
            result = prefill(core, rs, arms, folder)
            order, lengths, split, _ = result
            save(record, dict(signature=self.signature, order=order, sizes=lengths.tolist(), split=split))
            return result
        order, lengths, _ = groups(core, rs, 6)
        adapters = {k: load_adapter(v) for k, v in arms.items() if v}
        split = min(i for layers in adapters.values() for i in layers)
        want = dict(signature=self.signature, order=order, sizes=lengths.tolist(), split=split)
        check(read(record) == want, "Decoder settings or prompt order changed")
        log("restored prompt caches")
        return order, lengths, split, adapters

    def save(self, slots, iteration):
        rows = active(slots)
        if not rows:
            return
        meta = dict(signature=self.signature, iteration=iteration, ids=[r["ids"] for r in slots])
        state = {"meta": torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)}
        for layer in range(DEPTH):
            state[str(layer)] = torch.cat([item["past"][layer] for item in rows])
        temp = self.progress.with_suffix(".pending")
        save_file(state, str(temp))
        temp.replace(self.progress)

    def restore(self, slots):
        if not self.progress.exists():
            return 0
        state = load_file(str(self.progress))
        meta = json.loads(bytes(state["meta"].tolist()))
        check(meta["signature"] == self.signature, "Different decoder state")
        for item, ids in zip(slots, meta["ids"], strict=True):
            check(
                1 <= len(ids) <= 256 and item["ids"][0] == ids[0] and EOS not in ids[:-1], "Invalid snapshot"
            )
            item["ids"] = ids
        rows = active(slots)
        sizes = [len(item["ids"]) - 1 for item in rows]
        for layer in range(DEPTH):
            for item, kv in zip(rows, state[str(layer)].split(sizes), strict=True):
                item["past"][layer] = kv
        log("restored", len(rows), "sequences at pass", meta["iteration"])
        return meta["iteration"]


def run(model, work, trained):
    queries = read(work / "prompts.json")
    check(fingerprint(queries) == read(ROOT / "frozen.json")["prompts_sha256"], "Unexpected prompts")
    meta = protocol(trained, str(torch.__version__))
    dest = work / "predictions.json"
    if dest.exists():
        validate(queries, read(dest), meta)
        log("complete predictions already present")
        return
    arms = model_paths(trained)
    core = Core(model)
    folder = work / "decode"
    cache = Checkpoint(folder, meta)
    samples = paired(core, queries, arms, folder, checkpoint=cache)
    results = dict(meta=meta, samples=samples)
    validate(queries, results, meta)
    save(dest, results)
    for arm, rows in samples.items():
        log(arm, len(rows), "attempts,", sum(r["eos"] for r in rows), "with EOS")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--trained", type=Path, default=ROOT / "results")
    args = cli.parse_args()
    run(args.model, args.work, args.trained)
