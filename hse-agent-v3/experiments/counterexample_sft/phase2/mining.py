"""Deterministic CodeContests+ projection and sandboxed differential tests."""

import argparse
import collections
import concurrent.futures
import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import judge_sandbox as sandbox  # noqa: E402

REV = "7b2a154ae94d502300c69b21fc91c3c023f27064"
PARQUET = "4501a6ab694177803a90d03089f8082f8664dc62905a7961842335a514d5db79"
SHARDS = 6
# Manually reviewed tasks with a unique, non-floating output. Exclude ABC150 A and AGC014 A.
INDICES = (
    4,
    6,
    13,
    16,
    17,
    19,
    20,
    27,
    28,
    30,
    34,
    38,
    39,
    41,
    44,
    46,
    51,
    60,
    77,
    80,
    87,
    89,
    103,
    126,
    128,
    130,
    133,
    139,
    152,
    154,
    163,
    167,
    179,
    184,
    200,
    207,
    215,
    218,
    226,
    230,
    234,
    244,
    245,
    263,
    267,
    298,
    304,
    312,
    315,
    318,
    322,
    338,
    349,
    360,
    361,
    370,
    389,
    395,
    397,
    410,
    415,
    430,
    441,
    461,
    465,
    472,
    474,
    479,
    489,
    498,
    502,
    508,
    516,
    527,
    530,
    535,
    542,
    563,
    564,
    582,
)
DEV = (17, 46, 103, 154, 207, 322, 395, 441, 508, 564)
CASE_INSENSITIVE = {
    "287_A",
    "863_A",
    "80_A",
    "1301_A",
    "1025_A",
    "1111_A",
    "887_A",
    "1542_A",
    "230_B",
    "697_A",
}
LIMIT = 140


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def scripts(items, limit):
    unique = {}
    for i, rec in enumerate(items):
        src = rec["code"].strip() if rec["code"] else ""
        if rec["language"] != "py3" or not 16 <= len(src) <= 1100 or "<|" in src or "\0" in src:
            continue
        unique.setdefault(sha(src), [i, src])
    return [unique[key] for key in sorted(unique)[:limit]]


def compact(i, row):
    desc = re.split(r"\n(?:Examples?|Sample Input(?: 1)?)\s*\n", row["description"])[0].strip()
    if "<|" in desc or not desc or row["source"] not in ("AtCoder", "Codeforces"):
        raise ValueError(i)
    tests = {}
    for j, test in enumerate(row["test_cases"] or []):
        x, y = test["input"], test["output"]
        if not x or not y or len(x.encode()) > 160 or len(y) > 128 or "<|" in x or not x.isascii():
            continue
        if not x.strip() or not y.strip() or "\0" in x:
            continue
        tests.setdefault(" ".join(x.split()), [j, x, y])
    return dict(
        index=i,
        source=row["source"],
        task=row["id"],
        statement=desc,
        cpu=min(3, max(row["time_limit"] / 1000, 1)),
        mb=min(512, max(row["memory_limit"], 64)),
        tests=sorted(tests.values(), key=lambda z: sha(z[1]))[:12],
        gold=scripts(row["correct_submissions"], 10),
        bugs=scripts(row["incorrect_submissions"], 140),
    )


def projection(path, shard):
    import pyarrow.parquet as pq

    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PARQUET:
            raise ValueError("Unexpected CodeContests+ revision")
    want = set(INDICES if shard is None else INDICES[shard::SHARDS])
    table = pq.ParquetFile(path)
    cols = [
        "description",
        "id",
        "source",
        "time_limit",
        "memory_limit",
        "correct_submissions",
        "incorrect_submissions",
        "test_cases",
    ]
    tasks = []
    i = 0
    for b in table.iter_batches(columns=cols, batch_size=4, use_threads=False):
        for j in range(len(b)):
            if i in want:
                tasks.append(compact(i, b.slice(j, 1).to_pylist()[0]))
            i += 1
        if i > max(want):
            break
    if {r["index"] for r in tasks} != want:
        raise ValueError("Incomplete projection")
    return tasks


def fingerprint(tasks):
    return sha(canonical(tasks))


def same(task, expected, actual):
    if task in CASE_INSENSITIVE:
        expected, actual = expected.lower(), actual.lower()
    return expected.split() == actual.split()


def run_one(settings, task, source, tests, stop=99):
    def run():
        with sandbox.open_box(settings, task["cpu"], task["mb"] * 1024**2, len(tests) + 1) as box:
            if sandbox.observe(box, "build", source.encode())["verdict"] != "success":
                return {"checks": []}
            checks = []
            faults = 0
            for j, x, y in tests:
                outcome = sandbox.observe(box, "run", x.encode())
                status = outcome["verdict"]
                if status != "success" or "stdout_b64" in outcome:
                    checks.append([j, "exception", None])
                    if status in ("local_limit", "wall_timeout"):
                        break
                    if len(checks) >= 2 and all(r[1] == "exception" for r in checks):
                        break
                    continue
                actual = outcome["stdout"]
                hit = not same(task["task"], y, actual)
                checks.append([j, "wa" if hit else "ok", sha(actual)])
                faults += hit
                if faults >= stop:
                    break
            return {"checks": checks}

    result = sandbox.retry_infrastructure(run, 1)
    if "checks" not in result:
        raise RuntimeError("Sandbox unavailable")
    return result["checks"]


def mine(task, settings):
    started = time.monotonic()
    votes = collections.Counter()
    rejected = set()
    gold = []
    for j, src in task["gold"]:
        checks = run_one(settings, task, src, task["tests"])
        gold.append([j, sha(src), checks])
        for k, verdict, _ in checks:
            if verdict == "ok":
                votes[k] += 1
            if verdict == "wa":
                rejected.add(k)
        if all(votes[k] >= 2 or k in rejected for k, _, _ in task["tests"]):
            break
    approved = [t for t in task["tests"] if t[0] not in rejected and votes[t[0]] >= 2]
    attempts = []
    good = 0
    if approved:
        for j, src in task["bugs"]:
            tests = sorted(approved, key=lambda t: sha(sha(src) + t[1]))[:9]
            checks = run_one(settings, task, src, tests, stop=3)
            attempts.append([j, sha(src), checks])
            good += sum(t[1] == "wa" for t in checks)
            if good >= LIMIT:
                break
    print(
        "task",
        task["index"],
        "cases",
        len(approved),
        "solutions",
        len(attempts),
        "witnesses",
        good,
        "seconds",
        round(time.monotonic() - started),
        flush=True,
    )
    return dict(index=task["index"], fingerprint=fingerprint(task), controls=gold, attempts=attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["extract", "execute", "local"])
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.op == "local":
        tasks = projection(args.source, None)
        args.dest.write_text(canonical(tasks))
        print(canonical([fingerprint(tasks[i::SHARDS]) for i in range(SHARDS)]))
        return
    if args.shard is None:
        parser.error("--shard is required")
    if args.op == "extract":
        data = projection(args.source, args.shard)
        args.dest.write_text(canonical(data))
        return
    tasks = json.loads(args.source.read_bytes())
    if fingerprint(tasks) != json.loads((HERE / "projections.json").read_bytes())[args.shard]:
        raise ValueError("Unexpected data")
    settings = sandbox.preflight()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(mine, t, settings) for t in tasks]
        results = []
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
            args.dest.write_text(canonical(sorted(results, key=lambda t: t["index"])))


if __name__ == "__main__":
    main()
