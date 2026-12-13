"""Pack a frozen evaluation for a one-use Linux runner. No SSH server or public data branch.

Transport is GitHub repository_dispatch, NOT encryption. Use only public benchmark
submissions, never secrets. The runner accepts only files from the exact digest
allowlist reviewed in the repository. No model or participant code runs on the host.
"""
import argparse
import base64
import hashlib
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import benchmark_score as bs
import judge

HERE = Path(__file__).resolve().parent
STUDY = HERE / "study"
ARMS = {"atcoder": ["base", "adapter"], "codeforces": ["base", "adapter", "adapter_statement_only"]}
EVENT = "counterexample-judge-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def filenames():
    for dataset, arms in ARMS.items():
        for name in ("test_prompts.jsonl", "test_pairs.jsonl"):
            yield f"{dataset}/{name}"
        for arm in arms:
            for suffix in ("", ".meta.json"):
                yield f"samples/{dataset}/{arm}.jsonl{suffix}"


def packet_from_zip(archive):
    """Check all public reference strings locally before projecting large witnesses to hashes."""
    frozen = read(STUDY / "frozen.json")
    bs.require(judge.file_digest(archive) == frozen["archive_sha256"], "Unexpected Colab archive")
    with zipfile.ZipFile(archive) as z:
        hashes = json.loads(z.read("checksums.json"))
        blobs = {name: z.read(name) for name in filenames()}
        bs.require(all(digest(raw) == hashes[k] for k, raw in blobs.items()), "Invalid file hash")
    name = "atcoder/test_pairs.jsonl"
    rows = [json.loads(line) for line in blobs[name].splitlines()]
    for pair in rows:
        bs.witness_hashes(pair)
        oracle = bs.resolve_oracle(pair, include_extra=True)
        for w in pair["published_witnesses"]:
            if "stdin" in w and "expected" in w:
                bs.require(oracle.matches(oracle.expected(w["stdin"]), w["expected"]), "Oracle disagreement")
            if w["stdin_bytes"] > 32768:
                w.pop("stdin", None)
    blobs[name] = "".join(json.dumps(p, ensure_ascii=False)+"\n" for p in rows).encode()
    return {k: v.decode() for k, v in blobs.items()}


def validate(files):
    bs.require(set(files) == set(filenames()), "Wrong set of inputs")
    fingerprints = {p: digest(data.encode()) for p, data in files.items()}
    bs.require(fingerprints == read(STUDY / "frozen.json")["evaluation_files"], "Unexpected evaluation bytes")


def pack(files):
    validate(files)
    payload = json.dumps(files, ensure_ascii=False, sort_keys=True).encode()
    encoded = base64.b64encode(lzma.compress(payload)).decode()
    event = {"event_type": EVENT, "client_payload": {"data": encoded}}
    bs.require(len(json.dumps(event)) < 65535, "Dispatch too large")
    return event


def unpack(event_path, folder):
    event = read(event_path)
    bs.require(event.get("action", event.get("event_type")) == EVENT, "Unexpected event")
    packet = event["client_payload"]["data"]
    bs.require(isinstance(packet, str) and len(packet) < 65535, "Invalid data length")
    z = lzma.LZMADecompressor(memlimit=32*1024**2)
    raw = z.decompress(base64.b64decode(packet, validate=True), max_length=2*1024**2)
    bs.require(z.eof and not z.unused_data, "Oversized or concatenated input")
    files = json.loads(raw)
    validate(files)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in filenames():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[name].encode())


def check_inputs(source):
    for platform, arms in ARMS.items():
        pairs = bs.read_pairs(source/platform/"test_pairs.jsonl", source/platform/"test_prompts.jsonl")
        fingerprint = judge.file_digest(source/platform/"test_prompts.jsonl")
        metadata = {}
        for arm in arms:
            path = source/"samples"/platform/(arm+".jsonl")
            metadata[arm], _ = bs.read_arm(path, arm, pairs, fingerprint)
        bs.check_comparison(metadata)


def record(out, platform):
    """Release only verdicts, runtimes, hashes and anonymous pair identifiers."""
    summary = read(out/"summary.json")
    summary.pop("examples", None)
    rows = []
    for arm in ARMS[platform]:
        for row in judge.records(out/(arm+".scored.jsonl")):
            item = {key: row[key] for key in ("attempt", "verdict", "model", "problem_id", "seed")}
            item["pair_sha256"] = bs.text_digest(row["pair_id"])
            for name in ("stdin", "stdout", "expected"):
                if name in row:
                    item[name+"_sha256"] = bs.text_digest(row[name])
            if "stdout_b64" in row:
                item["stdout_sha256"] = digest(base64.b64decode(row["stdout_b64"]))
            if "metrics" in row:
                for key in ("exit_code", "signal", "wall_seconds", "cpu_seconds", "stdout_truncated"):
                    item[key] = row["metrics"].get(key)
            rows.append(item)
    exclusions = [{"pair_sha256": bs.text_digest(row["pair_id"]), "reason": row["reason"]}
                  for row in judge.records(out/"exclusions.jsonl")]
    return {"summary": summary, "rows": rows, "excluded": exclusions,
            "judge_config": read(out/"judge_config.json")}


def execute(event_path, dest):
    settings = bs.preflight()
    os.umask(0o077)
    result = {"runtime": settings["image"], "platforms": {}}
    with tempfile.TemporaryDirectory(prefix="qwen-eval-") as work:
        source = Path(work)/"input"
        unpack(event_path, source)
        check_inputs(source)
        for ds, arms in ARMS.items():
            output = Path(work)/("score-"+ds)
            samples = source/"samples"/ds
            flags = (["--include-extra"] if ds == "atcoder" else
                     ["--statement-only", str(samples/"adapter_statement_only.jsonl")])
            cmd = [sys.executable, "-BEs", str(HERE/"benchmark_score.py"), "execute",
                   "--pairs", str(source/ds/"test_pairs.jsonl"), "--prompts", str(source/ds/"test_prompts.jsonl"),
                   "--baseline", str(samples/"base.jsonl"), "--adapter", str(samples/"adapter.jsonl"),
                   "--out", str(output), *flags]
            print("Scoring", ds, flush=True)
            subprocess.run(cmd, check=True)
            result["platforms"][ds] = record(output, ds)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    dest.chmod(0o644)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pack", "verify", "execute"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bs.require(not args.output.resolve().is_relative_to(HERE.parents[2]), "Write evidence outside Git")
    if args.mode == "pack":
        event = pack(packet_from_zip(args.source))
        with args.output.open("x") as f:
            json.dump(event, f)
    elif args.mode == "verify":
        unpack(args.source, args.output)
        check_inputs(args.output)
    else:
        execute(args.source, args.output)


if __name__ == "__main__":
    main()
