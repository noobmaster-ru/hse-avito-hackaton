"""Reconstruct local splits from pinned CodeContests+ and anonymized judge outputs."""

import argparse
import collections
import gzip
import json
from pathlib import Path
from mining import INDICES, DEV, SHARDS, canonical, fingerprint, sha
from rewards import SIZES, domain
from replay import SYSTEM, SEP, DATASETS, HERE, prepare, rows, encoded

EVIDENCE = HERE / "labels.json.gz"


def must(test):
    if not test:
        raise ValueError("Invalid provenance or split")


def prompt(task, src):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Problem statement:\n" + task["statement"] + SEP + src},
    ]


def check(rows):
    out = {j: (label, digest) for j, label, digest in rows}
    must(
        len(out) == len(rows)
        and all(
            label in ("ok", "wa", "exception")
            and (digest is None if label == "exception" else len(digest) == 64)
            for label, digest in out.values()
        )
    )
    return out


def sources(folder):
    by_task = []
    for i in range(SHARDS):
        part = json.loads((folder / f"ccplus-index-{i}" / f"index-{i}.json").read_bytes())
        must([t["index"] for t in part] == list(INDICES[i::SHARDS]))
        by_task += part
    return dict(pairs=by_task, rewards=json.loads((folder / "rewards.json").read_bytes()))


def sft(task, run):
    must(fingerprint(task) == run["fingerprint"])
    votes = collections.Counter()
    rejected = set()
    gold = set()
    for j, digest, observations in run["controls"]:
        must(digest == sha(dict(task["gold"])[j]) and digest not in gold)
        gold.add(digest)
        for k, (label, _) in check(observations).items():
            if label == "ok":
                votes[k] += 1
            if label == "wa":
                rejected.add(k)
    cases = {j: (x, y) for j, x, y in task["tests"] if j not in rejected and votes[j] >= 2}
    for j, digest, observations in run["attempts"]:
        src = dict(task["bugs"])[j]
        must(sha(src) == digest)
        if digest in gold:
            continue
        for k, (status, out) in check(observations).items():
            x, y = cases[k]
            if status != "wa":
                continue
            must(out != sha(y))
            yield dict(
                task=task["index"],
                source=task["source"],
                problem_id=task["task"],
                program=j,
                test=k,
                code_sha256=digest,
                stdout_sha256=out,
                messages=prompt(task, src) + [{"role": "assistant", "content": x}],
            )


def reward_rows(tasks, runs):
    must({x["index"] for x in runs} == set(SIZES))
    for run in runs:
        t = tasks[run["index"]]
        table = domain(run["index"])
        keys = list(dict.fromkeys([x.strip() for _, x, _ in t["tests"]] + list(table)))
        must(fingerprint(t) == run["task_sha256"] and sorted(keys) == sorted(table))
        must(run.get("keys", keys) == keys)
        for rec in run["chosen"]:
            src = dict(t["bugs"])[rec["program"]]
            must(sha(src) == rec["code_sha256"])
            labels = check(rec["checks"])
            must(sorted(labels) == list(range(len(keys))))
            rewards = {x: int(labels[i][0] == "wa") for i, x in enumerate(keys)}
            must(set(rewards.values()) == {0, 1} and {x[0] for x in labels.values()} == {"ok", "wa"})
            yield dict(
                task=run["index"],
                problem_id=t["task"],
                program=rec["program"],
                code_sha256=sha(src),
                messages=prompt(t, src),
                rewards=rewards,
            )


def report(rows):
    return dict(
        pairs=len(rows),
        programs=len({r["code_sha256"] for r in rows}),
        tasks=len({r["task"] for r in rows}),
        per_task=dict(sorted(collections.Counter(r["problem_id"] for r in rows).items())),
        sha256=fingerprint(rows),
    )


def assemble(local, evidence, verified):
    tasks = {t["index"]: t for t in local}
    must(sorted(tasks) == list(INDICES))
    must(
        [fingerprint(local[i::SHARDS]) for i in range(SHARDS)]
        == json.loads((HERE / "projections.json").read_bytes())
    )
    blocked = json.loads((HERE / "exclusions.json").read_bytes())
    must(fingerprint(blocked) == "68f80243997882f339daa692405e2d76baf8f4528d1073872922dcc7b98836d5")

    def norm(text):
        return sha(" ".join(text.lower().split()))

    held_text = set(blocked["normalized_statements"])
    held_code = set(blocked["programs"])
    must(len(held_code) == 75 and len(held_text) == 23)
    if verified is not None:
        prompts = prepare(verified)[2]
        must(
            held_text
            == {
                norm(r["messages"][1]["content"].split(SEP)[0].removeprefix("Problem statement:\n"))
                for rs in prompts.values()
                for r in rs
            }
        )
        must(
            held_code
            == {sha(r["code"].strip()) for ds in DATASETS for r in rows(verified / ds / "test_pairs.jsonl")}
        )
    must(all(norm(t["statement"]) not in held_text for t in local))
    rl = list(reward_rows(tasks, evidence["rewards"]))
    used = held_code | {r["code_sha256"] for r in rl}
    must(len(used) == len(held_code) + len(rl))
    results = {"grpo": rl}
    count = 0
    for role in ["dev", "train"]:
        result = []
        for run in sorted(evidence["pairs"], key=lambda x: x["index"]):
            i = run["index"]
            if i in SIZES or (i in DEV) != (role == "dev"):
                continue
            successes = list(sft(tasks[i], run))
            count += len(successes)
            successes = [r for r in successes if r["code_sha256"] not in used]
            successes.sort(key=lambda r: fingerprint([20261208, r["task"], r["program"], r["test"]]))
            batch = successes[:130]
            result.extend(batch)
            used.update(r["code_sha256"] for r in batch)
        must(len(result) == len({(r["code_sha256"], r["messages"][-1]["content"]) for r in result}))
        results[role] = result
    stats = {k: report(v) for k, v in results.items()}
    stats["available_wa_outside_rl"] = count
    stats["judge_runs"] = [49185706718, 49186521768]
    return results, stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", type=Path)
    cli.add_argument(
        "verified",
        type=Path,
        nargs="?",
        help="Optional original replay directory for cross-checking the frozen exclusion hashes",
    )
    cli.add_argument("dest", type=Path)
    cli.add_argument("--evidence", type=Path)
    args = cli.parse_args()
    if args.evidence and not args.verified:
        cli.error("Rebuilding labels requires the original held-out set")
    evidence = sources(args.evidence) if args.evidence else json.loads(gzip.decompress(EVIDENCE.read_bytes()))
    results, stats = assemble(json.loads(args.tasks.read_bytes()), evidence, args.verified)
    if args.evidence:
        for run in evidence["rewards"]:
            run.pop("keys")
        EVIDENCE.write_bytes(gzip.compress(canonical(evidence).encode(), mtime=0))
        (HERE / "dataset.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    else:
        must(json.loads((HERE / "dataset.json").read_bytes()) == stats)
    args.dest.mkdir(exist_ok=True, parents=True)
    for k, data in results.items():
        print(k, {a: b for a, b in stats[k].items() if a != "per_task"})
        (args.dest / (k + ".jsonl")).write_bytes(encoded(data))


if __name__ == "__main__":
    main()
