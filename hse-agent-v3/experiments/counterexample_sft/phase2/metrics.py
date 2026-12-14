"""Rebuild paired descriptive statistics from anonymous evidence only."""

import argparse
import collections
import csv
import json
from pathlib import Path
import random
from evaluate import HERE, DATASETS, annotations, bs, rows
from replay import prepare, api

MODELS = ("base", "adapter", "coder_next", "sft", "grpo")
SETS = {"atcoder": (48, 17), "codeforces": (27, 6), "pooled": (75, 23)}


def require(cond):
    if not cond:
        raise ValueError("Inconsistent attempt ledger")


def baseline(root, large):
    prepare(root)
    registry = json.loads((HERE.parent / "study/frozen.json").read_bytes())["evaluation_files"]
    next_files = json.loads((HERE.parent / "study/frozen_next.json").read_bytes())["evaluation_files"]
    old = {}
    for ds in DATASETS:
        controls = annotations(root, ds)
        for arm in MODELS[:3]:
            filename = f"samples/{ds}/{arm}.jsonl"
            path = (large if arm == "coder_next" else root) / filename
            require(
                api.judge.file_digest(path) == (next_files if arm == "coder_next" else registry)[filename]
            )
            seen = collections.defaultdict(set)
            for rec in sorted(rows(path), key=lambda r: r["attempt"]):
                key = rec["pair_id"]
                x = rec["stdin"].rstrip("\n")
                flags = [int(x in controls[key]), int(x in seen[key])]
                seen[key].add(x)
                old[arm, bs.text_digest(key), rec["attempt"]] = [bs.text_digest(rec["stdin"]), *flags]
    flags = []
    with (HERE.parent / "study/attempts.csv").open() as f:
        for r in csv.DictReader(f):
            if r["model"] not in MODELS[:3]:
                continue
            k = r["model"], r["pair_sha256"], int(r["attempt"])
            actual, sample, dup = old.pop(k)
            require(actual == r["stdin_sha256"])
            flags.append([*k, sample, dup])
    require(not old)
    with (HERE / "original_flags.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "pair_sha256", "attempt", "sample", "duplicate"])
        w.writerows(flags)


def load(paths):
    data = {}

    def key(r):
        return r["model"], r["pair_sha256"], int(r["attempt"])

    with (HERE / "original_flags.csv").open() as f:
        flags = {key(r): r for r in csv.DictReader(f)}
    for fn in [HERE.parent / "study/attempts.csv", *paths]:
        with fn.open() as f:
            for r in csv.DictReader(f):
                if r["model"] not in MODELS:
                    continue
                arm, pair, i = key(r)
                if fn.parent != HERE:
                    r.update(flags.pop(key(r)))
                    arm = "v1_" + arm
                row = data.setdefault(pair, dict(task=r["problem_id"], seeds={}, arms={}))
                require(row["task"] == r["problem_id"] and row["seeds"].setdefault(i, r["seed"]) == r["seed"])
                if r["verdict"] in ("wrong_answer", "match"):
                    require(
                        r["exit_code"] == "0"
                        and r["signal"] in ("", "0")
                        and r["stdout_truncated"] == "False"
                    )
                    require(len(r["expected_sha256"]) == len(r["stdout_sha256"]) == 64)
                    if r["verdict"] == "wrong_answer":
                        require(r["expected_sha256"] != r["stdout_sha256"])
                require(
                    r["verdict"]
                    in {
                        "match",
                        "wrong_answer",
                        "invalid_input",
                        "runtime_error",
                        "time_limit",
                        "wall_timeout",
                        "local_limit",
                        "abnormal_exit",
                        "memory_limit",
                    }
                )
                answers = row["arms"].setdefault(arm, {})
                require(i not in answers and r["sample"] in ("0", "1") and r["duplicate"] in ("0", "1"))
                answers[i] = r
    require(not flags)
    arms = sorted(next(iter(data.values()))["arms"])
    for r in data.values():
        require(sorted(r["arms"]) == arms)
        for answers in r["arms"].values():
            require(set(answers) == set(range(1, 6)))
    return list(data.values()), arms


def success(row, arm, k=5):
    return int(any(row["arms"][arm][i]["verdict"] == "wrong_answer" for i in range(1, k + 1)))


def counts(group, arm):
    answers = [r for row in group for r in row["arms"][arm].values()]
    return dict(
        n=len(group),
        at1=sum(success(r, arm, 1) for r in group),
        at5=sum(success(r, arm) for r in group),
        cumulative=[sum(success(r, arm, k) for r in group) for k in range(1, 6)],
        valid_at5=sum(
            any(r["verdict"] != "invalid_input" for r in row["arms"][arm].values()) for row in group
        ),
        valid_first_occurrences=sum(
            r["verdict"] != "invalid_input" and r["duplicate"] == "0" for r in answers
        ),
        attempts=len(answers),
        valid=sum(r["verdict"] != "invalid_input" for r in answers),
        public=sum(int(r["sample"]) for r in answers),
        duplicate=sum(int(r["duplicate"]) for r in answers),
        outcomes=dict(collections.Counter(r["verdict"] for r in answers)),
    )


def paired(group, a, b):
    pools = collections.defaultdict(lambda: collections.defaultdict(list))
    wins = losses = 0
    for r in group:
        delta = success(r, b) - success(r, a)
        pools[r["task"].startswith("CF-")][r["task"]].append(delta)
        wins += delta == 1
        losses += delta == -1
    clusters = [[(sum(v), len(v)) for _, v in sorted(tasks.items())] for _, tasks in sorted(pools.items())]
    rng = random.Random(20261208)
    values = []
    for _ in range(10000):
        draws = [p for tasks in clusters for p in rng.choices(tasks, k=len(tasks))]
        values.append(sum(p[0] for p in draws) / sum(p[1] for p in draws))
    values.sort()
    return dict(
        wins=wins,
        losses=losses,
        delta_pp=round(100 * (wins - losses) / len(group), 2),
        paired_task_ci95_pp=[round(100 * values[j], 2) for j in [249, 9749]],
    )


def compute(files):
    data, arms = load(files)
    results = {}
    for ds, (n, t) in SETS.items():
        group = [r for r in data if ds == "pooled" or (ds == "codeforces") == r["task"].startswith("CF-")]
        require(len(group) == n and len({r["task"] for r in group}) == t)
        contrasts = [("v1_" + k, k) for k in MODELS[:3]] + [
            ("base", "adapter"),
            ("base", "sft"),
            ("adapter", "sft"),
            ("sft", "grpo"),
            ("coder_next", "sft"),
            ("coder_next", "grpo"),
            ("coder_next", "adapter"),
        ]
        results[ds] = dict(
            counts={k: counts(group, k) for k in arms},
            paired={a + "_to_" + b: paired(group, a, b) for a, b in contrasts if {a, b} <= set(arms)},
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", nargs=2, type=Path, metavar=("VERIFIED", "NEXT"))
    args = cli.parse_args()
    if args.baseline:
        baseline(*args.baseline)
    result = compute(
        [HERE / name for name in ("next.csv", "small.csv", "trained.csv") if (HERE / name).exists()]
    )
    print(result["pooled"]["paired"])
    (HERE / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
