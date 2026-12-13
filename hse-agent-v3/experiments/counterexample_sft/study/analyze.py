"""Reproduce the published comparison from anonymized verdicts. Python 3.10+, no GPU."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import argparse
import csv
import hashlib
import json
import random

HERE = Path(__file__).resolve().parent
COMMON = ("base", "adapter", "coder_next")
EXTRA = "adapter_statement_only"
PREDECLARED = {"abc129_a", "abc135_b", "abc144_b", "abc150_a", "abc157_c", "abc169_c", "agc004_a", "agc014_a"}
METRICS = ("success_at_1", "success_at_5", "valid_at_1", "valid_at_5", "valid_fraction")
DOMAINS = {"atcoder": (48, 17), "codeforces": (27, 6)}
TERMINAL = {
    "invalid_input",
    "wrong_answer",
    "match",
    "runtime_error",
    "time_limit",
    "wall_timeout",
    "memory_limit",
    "local_limit",
    "abnormal_exit",
    "compilation_error",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_attempts(path):
    programs = {}
    seeds = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        task = row["problem_id"]
        ds = "atcoder" if task.startswith("atcoder/") else "codeforces"
        require(ds == "atcoder" or task.startswith("CF-"), "Unknown task")
        key, arm, i = row["pair_sha256"], row["model"], int(row["attempt"])
        allowed = COMMON if ds == "atcoder" else COMMON + (EXTRA,)
        require(arm in allowed and i in range(1, 6) and len(key) == 64, "Unknown slot")
        rec = programs.setdefault(key, {"task": task, "ds": ds, "slots": {}})
        require(rec["task"] == task and (arm, i) not in rec["slots"], "Mismatched or duplicate slot")
        require(seeds.setdefault((key, i), row["seed"]) == row["seed"], "Seed mismatch")
        verdict = row["verdict"]
        require(verdict in TERMINAL and len(row["stdin_sha256"]) == 64, "No terminal verdict")
        if verdict in {"match", "wrong_answer"}:
            require(
                row["exit_code"] == "0" and row["signal"] in ("", "0") and row["stdout_truncated"] == "False",
                "Expected a normal exit with complete output",
            )
            require(len(row["stdout_sha256"]) == len(row["expected_sha256"]) == 64, "Missing output digest")
            require(
                verdict != "wrong_answer" or row["stdout_sha256"] != row["expected_sha256"], "Identical WA"
            )
        rec["slots"][arm, i] = row
    for ds, count in DOMAINS.items():
        subset = [p for p in programs.values() if p["ds"] == ds]
        require((len(subset), len({p["task"] for p in subset})) == count, "Cohort changed")
        for p in subset:
            arms = COMMON if ds == "atcoder" else COMMON + (EXTRA,)
            require(len(p["slots"]) == 5 * len(arms), "Missing attempt")
            for arm in arms:
                r = [p["slots"][arm, i] for i in range(1, 6)]
                v = [s["verdict"] for s in r]
                valid = [s != "invalid_input" for s in v]
                hits = [s == "wrong_answer" for s in v]
                p[arm] = {
                    "success_at_1": int(hits[0]),
                    "success_at_5": int(any(hits)),
                    "valid_at_1": int(valid[0]),
                    "valid_at_5": int(any(valid)),
                    "valid_fraction": sum(valid) / 5,
                    "hits": sum(hits),
                    "valid": sum(valid),
                    "unique_inputs": len({s["stdin_sha256"] for s in r}),
                    "unique_valid": len({s["stdin_sha256"] for s in r if s["verdict"] != "invalid_input"}),
                    "verdicts": Counter(v),
                }
    return programs


def interval(groups, draws=10000):
    """Stratified paired cluster bootstrap. Each draw keeps a task's solutions and all attempts together."""
    rng = random.Random(20261208)
    values = []
    for _ in range(draws):
        diff = total = 0
        for pool in groups:
            for d, n in rng.choices(pool, k=len(pool)):
                diff += d
                total += n
        values.append(100 * diff / total)
    values.sort()
    return [round(values[int(p * (draws - 1))], 2) for p in (0.025, 0.975)]


def summarize(group, arms):
    by_task = defaultdict(list)
    for p in group:
        by_task[p["task"]].append(p)
    out = {"n": len(group), "tasks": len(by_task), "arms": {}, "paired": {}}
    n = len(group)
    for arm in arms:
        totals = Counter()
        for p in group:
            totals.update(p[arm]["verdicts"])
        detail = {"verdicts": dict(totals)}
        for m in METRICS:
            vals = [p[arm][m] for p in group]
            factor = 5 if m == "valid_fraction" else 1
            detail[m] = {
                "hits": round(sum(vals) * factor),
                "n": factor * n,
                "pct": round(100 * mean(vals), 4),
                "macro_task_pct": round(
                    100 * mean(mean(p[arm][m] for p in ps) for ps in by_task.values()), 4
                ),
            }
        detail["unique_inputs_histogram"] = {
            str(k): sum(p[arm]["unique_inputs"] == k for p in group) for k in range(1, 6)
        }
        detail["programs_with_five_identical_inputs"] = detail["unique_inputs_histogram"]["1"]
        detail["programs_with_five_distinct_inputs"] = detail["unique_inputs_histogram"]["5"]
        for field in ("hits", "unique_valid", "unique_inputs"):
            detail[field] = sum(p[arm][field] for p in group)
        out["arms"][arm] = detail

    contrasts = [("adapter", "base"), ("coder_next", "adapter"), ("coder_next", "base")]
    if EXTRA in arms:
        contrasts.append(("adapter", EXTRA))
    for a, b in contrasts:
        deltas = {}
        for m in ("success_at_1", "success_at_5"):
            outcomes = Counter((p[a][m], p[b][m]) for p in group)
            clusters = defaultdict(list)
            for task, ps in sorted(by_task.items()):
                clusters[ps[0]["ds"]].append((sum(p[a][m] - p[b][m] for p in ps), len(ps)))
            deltas[m] = {
                "a_only": outcomes[1, 0],
                "b_only": outcomes[0, 1],
                "both": outcomes[1, 1],
                "neither": outcomes[0, 0],
                "delta_pp": round(100 * (outcomes[1, 0] - outcomes[0, 1]) / n, 4),
                "cluster_bootstrap_95_pp": interval(list(clusters.values())),
            }
        out["paired"][a + " minus " + b] = deltas
    out["success_5_by_task"] = {
        task: {"n": len(ps), **{a: sum(p[a]["success_at_5"] for p in ps) for a in arms}}
        for task, ps in sorted(by_task.items())
    }
    return out


def evaluate(file):
    values = list(read_attempts(file).values())
    at = [p for p in values if p["ds"] == "atcoder"]
    cf = [p for p in values if p["ds"] == "codeforces"]
    pre = [p for p in at if p["task"].split("/")[-1] in PREDECLARED]
    require(len(pre) == 28 and len({p["task"] for p in pre}) == 8, "Unexpected predeclared cohort")
    return {
        "combined": summarize(values, COMMON),
        "atcoder": summarize(at, COMMON),
        "codeforces": summarize(cf, COMMON + (EXTRA,)),
        "atcoder_predeclared": summarize(pre, COMMON),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify both the CSV and the reported metrics")
    args = parser.parse_args()
    file = HERE / "attempts.csv"
    expected = json.loads((HERE / "provenance.json").read_bytes())["attempts_sha256"]
    require(hashlib.sha256(file.read_bytes()).hexdigest() == expected, "Changed CSV")
    result = evaluate(file)
    dest = HERE / "evaluation.json"
    if args.check:
        require(json.loads(dest.read_bytes()) == result, "Published metrics differ")
    else:
        dest.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Cohort, programs, then [Success@1, Success@5, Valid@1, Valid@5, valid attempts]")
    for group, values in result.items():
        print(
            group,
            values["n"],
            {arm: [stats[m]["hits"] for m in METRICS] for arm, stats in values["arms"].items()},
        )


if __name__ == "__main__":
    main()
