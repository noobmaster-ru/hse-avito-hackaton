"""Verify V2 results without changing the historical scorer or publishing raw samples."""

import argparse
import base64
import csv
import hashlib
import json
import lzma
from pathlib import Path
from replay import prepare, encoded, rows, HERE, DATASETS
import benchmark_score as bs
import judge_sandbox as sb
import hosted_judge as hj

EVENT = "paired-v2"
ARMS = ("base", "adapter", "coder_next", "sft", "grpo")
OK = {
    "base": None,
    "adapter": "8b6881bb8b7ae7afe0a8a3f7db3faa5be89d7e6bd98436b0ae8c19c1faa63b16",
    "coder_next": None,
}
FIELDS = "problem_id pair_sha256 model attempt seed verdict stdin_sha256 expected_sha256 stdout_sha256 exit_code signal stdout_truncated sample duplicate".split()


def digest(x):
    return hashlib.sha256(x).hexdigest()


def packet(root, outputs, arms):
    _, _, prompts = prepare(root)
    files = {}
    manifest = {}
    for ds in DATASETS:
        files[ds] = (root / ds / "test_pairs.jsonl").read_text()
        pairs = {p["pair_id"]: p for p in rows(root / ds / "test_pairs.jsonl")}
        for arm in arms:
            path = outputs / ds / (arm + ".jsonl")
            meta = json.loads(path.with_suffix(".jsonl.meta.json").read_text())
            bs.require(meta["protocol"].get("prompt_version") == "v2", "Wrong version")
            if arm in OK:
                bs.require(meta["adapter_sha256"] == OK[arm], "Wrong checkpoint")
            if arm != "coder_next":
                bs.require(
                    meta["protocol"]["revision"] == "488639f1ff808d1d3d0ba301aef8c11461451ec5", "Wrong base"
                )
            # Validate extra PEFT arms with the same checks as the original adapter.
            if arm in ("sft", "grpo"):
                bs.report.sha256_field(meta, "adapter_sha256")
                mapping = {(r["pair_id"], r["attempt"]): r["stdin"] for r in rows(path)}
                bs.require(
                    meta["protocol_sha256"] == bs.fingerprint(meta["protocol"])
                    and meta["protocol"]["pairs_sha256"] == digest(encoded(prompts[ds]))
                    and meta["protocol"]["generation"] == bs.CONFIG["generation"]
                    and meta["protocol"]["seed"] == bs.CONFIG["seed"]
                    and meta["model"] == arm
                    and all(
                        r["seed"] == bs.attempt_seed(r["pair_id"], r["attempt"])
                        and r["protocol_sha256"] == meta["protocol_sha256"]
                        and r["model"] == arm
                        for r in rows(path)
                    )
                    and len(rows(path)) == 5 * len(pairs),
                    "Protocol changed",
                )
            else:
                meta, candidates = bs.read_arm(path, arm, pairs, digest(encoded(prompts[ds])))
                mapping = {k: r["stdin"] for k, r in candidates.items()}
            key = ds + "/" + arm
            files[key] = [[mapping[p, i] for i in range(1, 6)] for p in pairs]
            manifest[key] = dict(
                raw_sha256=digest(path.read_bytes()),
                inputs_sha256=digest(json.dumps(files[key]).encode()),
                metadata=meta,
            )
    packet = base64.b64encode(lzma.compress(json.dumps(files).encode())).decode()
    event = {"event_type": EVENT, "client_payload": {"data": packet}}
    bs.require(len(json.dumps(event)) < 65535, "Packet too large")
    return event, manifest


def unpack(event, manifest):
    bs.require(event.get("action", event.get("event_type")) == EVENT, "Unknown event")
    packet = event["client_payload"]["data"]
    bs.require(len(packet) < 65535, "Too long")
    z = lzma.LZMADecompressor(memlimit=32 * 1024**2)
    raw = z.decompress(base64.b64decode(packet, validate=True), max_length=2 * 1024**2)
    bs.require(z.eof and not z.unused_data, "Bad compression")
    files = json.loads(raw)
    registry = hj.read(hj.STUDY / "frozen.json")["evaluation_files"]
    arms = [a for a in ARMS if "atcoder/" + a in files]
    bs.require(
        arms and set(files) == set(DATASETS) | {ds + "/" + a for ds in DATASETS for a in arms}, "Bad file set"
    )
    output = []
    for ds in DATASETS:
        bs.require(digest(files[ds].encode()) == registry[ds + "/test_pairs.jsonl"], "Programs changed")
        pairs = [json.loads(line) for line in files[ds].splitlines()]
        for a in arms:
            key = ds + "/" + a
            bs.require(
                digest(json.dumps(files[key]).encode()) == manifest[key]["inputs_sha256"], "Samples changed"
            )
            bs.require(
                len(files[key]) == len(pairs) and all(len(r) == 5 for r in files[key]), "Incomplete arm"
            )
        for i, pair in enumerate(pairs):
            output.append((pair, {a: files[ds + "/" + a][i] for a in arms}))
    return output


def judge(tasks):
    settings = sb.preflight()
    results = []
    for n, (pair, arms) in enumerate(tasks):
        oracle = bs.resolve_oracle(pair, include_extra=True)
        qualification = sb.retry_infrastructure(lambda: bs.qualify(pair, oracle, settings), 2)
        bs.require(qualification["verdict"] == "qualified", "Qualification failed")
        for arm, inputs in arms.items():
            for i, text in enumerate(inputs, 1):
                result = sb.retry_infrastructure(
                    lambda: bs.score_one(pair, {"stdin": text}, oracle, settings), 2
                )
                bs.require(result["verdict"] != "infrastructure_error", "Judge failed")
                row = dict(
                    problem_id=pair["problem_id"],
                    pair_sha256=bs.text_digest(pair["pair_id"]),
                    model=arm,
                    attempt=i,
                    seed=bs.attempt_seed(pair["pair_id"], i),
                    verdict=result["verdict"],
                    stdin_sha256=bs.text_digest(text),
                )
                for k in ("stdout", "expected"):
                    if k in result:
                        row[k + "_sha256"] = bs.text_digest(result[k])
                if "stdout_b64" in result:
                    row["stdout_sha256"] = digest(base64.b64decode(result["stdout_b64"]))
                if "metrics" in result:
                    row.update(
                        {k: result["metrics"].get(k) for k in ["exit_code", "signal", "stdout_truncated"]}
                    )
                results.append(row)
        if n % 10 == 9:
            print(n + 1, "programs scored", flush=True)
    return dict(image=settings["image"], rows=results)


def annotations(root, ds):
    examples = {}
    for p, r in zip(
        rows(root / ds / "test_pairs.jsonl"), rows(root / ds / "test_prompts.jsonl"), strict=True
    ):
        bs.require(p["pair_id"] == r["pair_id"], "Unexpected order")
        if ds == "atcoder":
            section = (
                r["messages"][1]["content"].split("\nEXAMPLES:")[1].split("\n\nProposed Python solution:")[0]
            )
            tests = [s.split("\nOUTPUT:")[0].strip("\n") for s in section.split("\nINPUT:\n")[1:]]
        else:
            tests = [t["stdin"].rstrip("\n") for t in p["public_tests"]]
        examples[p["pair_id"]] = set(tests)
    return examples


def join(root, inputs, results, dest):
    evidence = {}
    for ds in DATASETS:
        samples = annotations(root, ds)
        for a in ARMS:
            path = inputs / ds / (a + ".jsonl")
            if not path.exists():
                continue
            seen = {}
            for r in sorted(rows(path), key=lambda r: r["attempt"]):
                key = r["pair_id"]
                x = r["stdin"].rstrip("\n")
                flags = seen.setdefault(key, set())
                evidence[a, bs.text_digest(key), r["attempt"]] = (
                    bs.text_digest(r["stdin"]),
                    int(x in samples[key]),
                    int(x in flags),
                )
                flags.add(x)
    data = json.loads(results.read_text())["rows"]
    for row in data:
        sha, row["sample"], row["duplicate"] = evidence.pop(
            (row["model"], row["pair_sha256"], row["attempt"])
        )
        bs.require(sha == row["stdin_sha256"], "Evidence mismatch")
    bs.require(not evidence, "Missing verdicts")
    with dest.open("w") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["pack", "verify", "judge", "join"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arms", choices=ARMS, nargs="+")
    args = parser.parse_args()
    frozen = HERE / "v2.json"
    manifest = json.loads(frozen.read_bytes()) if frozen.exists() else {}
    if args.op == "pack":
        event, added = packet(args.root, args.samples, args.arms)
        for key, val in added.items():
            bs.require(key not in manifest or val == manifest[key], "Frozen arm changed")
            manifest[key] = val
        print(len(unpack(event, manifest)), "programs", len(json.dumps(event)), "bytes")
        frozen.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        args.file.write_text(json.dumps(event))
    elif args.op == "join":
        join(args.root, args.samples, args.file, args.out)
    else:
        tasks = unpack(json.loads(args.file.read_bytes()), manifest)
        if args.op == "judge":
            args.out.write_text(json.dumps(judge(tasks)))


if __name__ == "__main__":
    main()
