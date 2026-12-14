"""Bind private attempts to the frozen inputs, run the Linux judge, export anonymous evidence."""

import argparse
import base64
import csv
import json
import lzma
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cohort import (
    ROOT,
    MULTI,
    InvalidInput,
    candidates,
    canonical,
    check,
    compare,
    fingerprint,
    frozen,
    oracle,
    read,
    save,
    sb,
    sha,
)
from model_io import CONFIG, attempt_seed, sha256_file

EVENT = "depth-v3"
ARMS = ("base", "tricky", "qv", "one", "three")
FIELDS = (
    "problem_id code_sha256 model attempt seed tokens eos stdin_sha256 normalized_sha256 "
    "duplicate qualification_input extra_cases verdict expected_sha256 stdout_sha256 exit_code signal stdout_truncated"
).split()
LIMIT = 2 * 1024**2
MANIFEST = ROOT / "generations.json"


def model_paths(trained):
    return dict(
        base=None,
        tricky=ROOT.parent / "study/adapter",
        qv=ROOT.parent / "phase2/results/sft",
        one=trained / "one/best",
        three=trained / "three/best",
    )


def protocol(trained, torch_version):
    check(
        CONFIG["generation"] == dict(attempts=5, max_tokens=256, top_p=0.95, temperature=0.7)
        and CONFIG["seed"] == 20261208,
        "Decoding parameters changed",
    )
    identity = {}
    for arm, path in model_paths(trained).items():
        if not path:
            identity[arm] = None
            continue
        model = sha256_file(path / "adapter_model.safetensors")
        if arm in ("one", "three"):
            hist = read(path.parent / "history.json")
            check(
                hist["complete"] and hist["sha256"] == model and len(hist["history"]) == 640,
                "Incomplete training",
            )
        if arm == "qv":
            check(
                model == read(path.parent / "sft_metrics.json")["conditions"][-1]["sha256"],
                "Wrong QV adapter",
            )
        if arm == "tricky":
            check(
                model == "8b6881bb8b7ae7afe0a8a3f7db3faa5be89d7e6bd98436b0ae8c19c1faa63b16",
                "Wrong V1 adapter",
            )
        identity[arm] = dict(weights_sha256=model, config_sha256=sha256_file(path / "adapter_config.json"))
    return dict(
        base=CONFIG["base"]["repo"],
        revision=CONFIG["base"]["revision"],
        adapters=identity,
        generation=CONFIG["generation"],
        seed=CONFIG["seed"],
        torch=torch_version,
        inference="CPU FP32, BF16 checkpoint and KV, inverse CDF with verified suffix proposals",
        holdout=read(ROOT / "frozen.json"),
    )


def cohort(path):
    tasks = frozen(path)
    evidence = read(ROOT / "qualification.json")
    queries = candidates(tasks, evidence)
    check(
        read(ROOT / "frozen.json")
        == dict(
            tasks=len(tasks),
            programs=len(queries),
            evidence_sha256=fingerprint(evidence),
            prompts_sha256=fingerprint(queries),
        ),
        "Cohort mismatch",
    )
    return {t["task"]: t for t in tasks}, queries


def validate(queries, predictions, meta):
    check(predictions["meta"] == meta, "Wrong prediction metadata")
    samples = predictions["samples"]
    check(set(samples) == set(ARMS), "Incomplete comparisons")
    rows = []
    expected = {(q["pair_id"], i) for q in queries for i in range(1, 6)}
    indexed = {}
    for arm in ARMS:
        mapping = {}
        for r in samples[arm]:
            key, i = r["pair_id"], r["attempt"]
            check(
                type(i) is int and (key, i) not in mapping and r["model"] == arm,
                "Duplicate or mislabeled attempt",
            )
            check(r["seed"] == attempt_seed(key, i) and isinstance(r["stdin"], str), "Bad seed or answer")
            n = r["tokens"]
            check(
                type(n) is int and type(r["eos"]) is bool and (0 <= n < 256 if r["eos"] else n == 256),
                "Bad token count",
            )
            mapping[key, i] = r
        check(set(mapping) == expected, "Missing attempts")
        indexed[arm] = mapping
    for q in queries:
        rows.append([indexed[a][q["pair_id"], i] for a in ARMS for i in range(1, 6)])
    return rows


def pack(queries, predictions):
    meta = protocol(ROOT / "results", predictions["meta"]["torch"])
    rows = validate(queries, predictions, meta)
    packet = [[r["stdin"] for r in group] for group in rows]
    manifest = dict(
        protocol=meta,
        order=list(ARMS),
        predictions_sha256=fingerprint(predictions),
        packet_sha256=fingerprint(packet),
        attempt_order_sha256=fingerprint(
            [
                [r["model"], r["seed"], r["tokens"], r["eos"], sha(r["stdin"]), sha(r["stdin"].rstrip("\n"))]
                for group in rows
                for r in group
            ]
        ),
        count=sum(map(len, packet)),
    )
    return manifest, packet, rows


def event(packet):
    raw = canonical(packet).encode()
    check(len(raw) <= LIMIT, "Packet too large")
    encoded = base64.b64encode(lzma.compress(raw, preset=6)).decode("ascii")
    obj = dict(event_type=EVENT, client_payload=dict(data=encoded))
    check(len(canonical(obj)) < 65500, "Use smaller dispatch envelopes")
    return obj


def unpack(obj, manifest, count):
    check(obj.get("action", obj.get("event_type")) == EVENT, "Unexpected event")
    data = base64.b64decode(obj["client_payload"]["data"], validate=True)
    stream = lzma.LZMADecompressor(memlimit=32 * 1024**2)
    raw = stream.decompress(data, max_length=LIMIT + 1)
    check(stream.eof and not stream.unused_data and len(raw) <= LIMIT, "Invalid archive")
    packet = json.loads(raw)
    check(
        fingerprint(packet) == manifest["packet_sha256"] and manifest["order"] == list(ARMS),
        "Different samples",
    )
    check(
        len(packet) == count
        and manifest["count"] == count * len(ARMS) * 5
        and all(
            type(row) is list and len(row) == len(ARMS) * 5 and all(isinstance(x, str) for x in row)
            for row in packet
        ),
        "Incomplete samples",
    )
    return packet


def judge(tasks, queries, obj):
    manifest = read(MANIFEST)
    check(manifest["protocol"] == protocol(ROOT / "results", manifest["protocol"]["torch"]), "Stale manifest")
    packet = unpack(obj, manifest, len(queries))
    settings = sb.preflight()

    def run(q, inputs):
        task = tasks[q["task"]]
        src = dict(task["bugs"])[q["program"]]
        records = compare(task, src, inputs, settings)
        return dict(pair_id=q["pair_id"], results=records)

    with ThreadPoolExecutor(max_workers=3) as executor:
        observations = list(executor.map(run, queries, packet))
    return dict(manifest_sha256=fingerprint(manifest), observations=observations)


def join(tasks, queries, predictions, verdicts, dest):
    manifest, _, groups = pack(queries, predictions)
    check(read(MANIFEST) == manifest and verdicts["manifest_sha256"] == fingerprint(manifest), "Wrong run")
    ledger = []
    for q, group, block in zip(queries, groups, verdicts["observations"], strict=True):
        key = q["task"]
        known = {" ".join(x.split()) for _, x, _ in tasks[key]["tests"]}
        check(q["pair_id"] == block["pair_id"], "Wrong program")
        seen = set()
        for r, record in zip(group, block["results"], strict=True):
            raw = r["stdin"]
            check(record["stdin_sha256"] == sha(raw), "Wrong input")
            verdict = record["verdict"]
            extra = False
            try:
                expected = oracle(key, raw)
            except InvalidInput:
                check(record == dict(stdin_sha256=sha(raw), verdict="invalid_input"), "Unexpected execution")
            else:
                check(
                    verdict not in ("invalid_input", "infrastructure_error", "sandbox_error", "cancelled")
                    and record["expected_sha256"] == sha(expected)
                    and len(record["stdout_sha256"]) == 64,
                    "Invalid observation",
                )
                if verdict in ("wrong_answer", "match"):
                    check(
                        record["exit_code"] == 0
                        and not record["signal"]
                        and record["stdout_truncated"] is False,
                        "Abnormal execution",
                    )
                if verdict == "wrong_answer":
                    check(record["stdout_sha256"] != sha(expected), "No difference")
                extra = key in MULTI and int(raw.split()[0]) != 1
            item = (r["model"], sha(raw.rstrip("\n")))
            row = {k: r[k] for k in ("model", "attempt", "seed", "tokens", "eos")}
            row.update(
                problem_id=key,
                code_sha256=q["pair_id"].rsplit("/", 1)[1],
                normalized_sha256=item[1],
                duplicate=int(item in seen),
                qualification_input=int(" ".join(raw.split()) in known),
                extra_cases=int(extra),
                **record,
            )
            seen.add(item)
            ledger.append(row)
    with dest.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    print(len(ledger), "observations verified", sha256_file(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("op", choices=["pack", "judge", "join"])
    cli.add_argument("tasks", type=Path)
    cli.add_argument("src", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--verdicts", type=Path)
    args = cli.parse_args()
    tasks, queries = cohort(args.tasks)
    data = read(args.src)
    if args.op == "pack":
        manifest, packet, _ = pack(queries, data)
        obj = event(packet)
        check(unpack(obj, manifest, len(queries)) == packet, "Invalid transport")
        check(not MANIFEST.exists() or read(MANIFEST) == manifest, "Generations already frozen")
        save(MANIFEST, manifest)
        save(args.dest, obj)
        print(manifest["count"], "attempts", len(canonical(obj)), "bytes")
    elif args.op == "judge":
        save(args.dest, judge(tasks, queries, data))
    else:
        check(args.verdicts is not None, "Missing judge result")
        join(tasks, queries, data, read(args.verdicts), args.dest)
