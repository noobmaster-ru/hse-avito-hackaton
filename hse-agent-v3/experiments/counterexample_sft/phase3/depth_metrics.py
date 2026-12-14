"""Recompute the registered study from public hashes, weights and execution evidence (stdlib only)."""

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict

from assess import (
    ROOT,
    ARMS,
    FIELDS,
    MANIFEST,
    attempt_seed,
    check,
    fingerprint,
    protocol,
    read,
    save,
    sha256_file,
)

RUNS = ROOT / "results"
LEDGER = ROOT / "attempts.csv"
METRICS = ROOT / "metrics.json"
OUTCOMES = {
    "invalid_input",
    "match",
    "wrong_answer",
    "non_utf8",
    "runtime_error",
    "abnormal_exit",
    "wall_timeout",
    "local_limit",
    "time_limit",
    "memory_limit",
    "cpu_limit",
}


def weights(path, digest, layers):
    cfg = read(path / "adapter_config.json")
    check(
        cfg["r"] == 8
        and cfg["lora_alpha"] == 16
        and cfg["lora_dropout"] == 0
        and cfg["layers_to_transform"] == layers
        and sorted(cfg["target_modules"]) == [a + "_proj" for a in "koqv"],
        "PEFT parameters changed",
    )
    file = path / "adapter_model.safetensors"
    check(sha256_file(file) == digest, "Wrong adapter bytes")
    shapes = {}
    for i in layers:
        for a, dim in zip("qkvo", [2048, 256, 256, 2048], strict=True):
            prefix = f"base_model.model.model.layers.{i}.self_attn.{a}_proj.lora_"
            shapes[prefix + "A.weight"] = [8, 2048]
            shapes[prefix + "B.weight"] = [dim, 8]
    with file.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        check(0 < n < 100000, "Invalid header")
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        check({k: v["shape"] for k, v in header.items()} == shapes, "Unexpected matrices")
        check(all(v["dtype"] == "F32" for v in header.values()), "Unexpected dtype")
        check(len(f.read()) == 4 * 102400 * len(layers), "Bad parameter count")


def training():
    old = ROOT.parent / "phase2/results"
    plan = read(old / "sft_metrics.json")
    schedule = read(old / "qv8.json")["history"]
    result = {}
    for arm, layers in (("one", [35]), ("three", [33, 34, 35])):
        folder = RUNS / arm
        r = read(folder / "history.json")
        cfg = r["config"]
        check(r["complete"] is True and r["signature"] == fingerprint(cfg), "Incomplete run")
        check(
            cfg["arm"] == arm
            and cfg["layers"] == layers
            and cfg["trainable"] == len(layers) * 102400
            and cfg["lr"] == 3e-4
            and cfg["batch"] == 8
            and cfg["frozen_bf16"] == 33
            and cfg["seed"] == 20261208
            and cfg["r"] == 8
            and cfg["alpha"] == 16
            and cfg["selection"] == plan["selection"]
            and cfg["summary"] == plan["data"],
            "Mismatched training",
        )
        check([v["step"] for v in r["validation"]] == [32, 160, 320, 480, 640], "Wrong checkpoint schedule")
        check(
            len(r["history"]) == 640 and sum(x["tokens"] for x in r["history"]) == 126948, "Incomplete epoch"
        )
        for i, (x, ref) in enumerate(zip(r["history"], schedule, strict=True), 1):
            check(
                x["step"] == i
                and x["tokens"] == ref["tokens"]
                and 0 < x["loss"] < math.inf
                and 0 < x["grad_norm"] < math.inf,
                "Unmatched batch",
            )
        best = min(r["validation"], key=lambda x: x["nll"])
        check(
            all(0 < v["nll"] < math.inf for v in r["validation"])
            and best == dict(step=r["best_step"], nll=r["best_nll"])
            and abs(r["best_nll"] - r["reloaded_nll"]) < 1e-5,
            "Incorrect model selection",
        )
        check(set(r["norms"]) == set(map(str, layers)), "Missing layers")
        for block in r["norms"].values():
            check(
                set(block) == {f"self_attn.{a}_proj" for a in "qkvo"}
                and all(0 < x < math.inf for x in block.values()),
                "Missing updates",
            )
        weights(folder / "best", r["sha256"], layers)
        if r["best_step"] != 640:
            weights(folder / "last", r["last_sha256"], layers)
        else:
            check(r["sha256"] == r["last_sha256"], "Unexpected final weights")
        result[arm] = dict(
            params=cfg["trainable"],
            initial_nll=r["initial_nll"],
            best=best,
            final_nll=r["validation"][-1]["nll"],
            history_sha256=sha256_file(folder / "history.json"),
        )
    check(
        abs(result["one"]["initial_nll"] - result["three"]["initial_nll"]) < 1e-4,
        "Different initial conditions",
    )
    return result


def digest(s):
    return re.fullmatch("[0-9a-f]{64}", s) is not None


def verify_row(r, seen):
    check(
        r["verdict"] in OUTCOMES and digest(r["stdin_sha256"]) and digest(r["normalized_sha256"]),
        "Invalid outcome",
    )
    check(
        r["eos"] in {"True", "False"}
        and 0 <= int(r["tokens"]) <= 256
        and (r["eos"] == "True") == (int(r["tokens"]) < 256),
        "Invalid length",
    )
    check(r["extra_cases"] in {"0", "1"} and r["qualification_input"] in {"0", "1"}, "Invalid flags")
    check(r["duplicate"] == str(int(r["normalized_sha256"] in seen)), "Incorrect duplicate")
    seen.add(r["normalized_sha256"])
    if r["verdict"] == "invalid_input":
        check(
            not any(
                r[k] for k in ("expected_sha256", "stdout_sha256", "exit_code", "signal", "stdout_truncated")
            )
            and r["extra_cases"] == "0",
            "Invalid input executed",
        )
    else:
        check(digest(r["expected_sha256"]) and digest(r["stdout_sha256"]), "Missing execution hashes")
        if r["verdict"] in ("wrong_answer", "match"):
            check(
                r["exit_code"] == "0" and r["signal"] in ("", "0") and r["stdout_truncated"] == "False",
                "Abnormal result",
            )
        if r["verdict"] == "wrong_answer":
            check(r["expected_sha256"] != r["stdout_sha256"], "Matches reference")


def load():
    manifest = read(MANIFEST)
    protocol_data = manifest["protocol"]
    check(
        protocol_data == protocol(RUNS, protocol_data["torch"]) and manifest["order"] == list(ARMS),
        "Wrong models",
    )
    lock = protocol_data["holdout"]
    evidence = read(ROOT / "qualification.json")
    check(
        fingerprint(evidence) == lock["evidence_sha256"] and len(evidence["tasks"]) == lock["tasks"],
        "Cohort changed",
    )
    pairs, order = [], []
    with LEDGER.open(newline="") as f:
        rows = csv.DictReader(f)
        check(rows.fieldnames == FIELDS, "Unexpected columns")
        for task in evidence["tasks"]:
            for solution in task["selected"]:
                key = solution["code_sha256"]
                pid = "cf-new/" + task["task"] + "/" + key
                arms = {}
                for arm in ARMS:
                    seen = set()
                    arms[arm] = []
                    for i in range(1, 6):
                        r = next(rows, None)
                        check(
                            r
                            and r["problem_id"] == task["task"]
                            and r["code_sha256"] == key
                            and r["model"] == arm
                            and int(r["attempt"]) == i
                            and int(r["seed"]) == attempt_seed(pid, i),
                            "Unpaired record",
                        )
                        verify_row(r, seen)
                        order.append(
                            [
                                arm,
                                int(r["seed"]),
                                int(r["tokens"]),
                                r["eos"] == "True",
                                r["stdin_sha256"],
                                r["normalized_sha256"],
                            ]
                        )
                        arms[arm].append(r)
                pairs.append(dict(task=task["task"], arms=arms))
        check(
            next(rows, None) is None
            and len(pairs) == lock["programs"]
            and len({p["task"] for p in pairs}) == lock["tasks"],
            "Extra or missing programs",
        )
    check(
        fingerprint(order) == manifest["attempt_order_sha256"] and len(order) == manifest["count"],
        "Attempts changed",
    )
    return pairs


def success(pair, arm, k=5, exclude=(), *, require_eos=False):
    return int(
        any(
            r["verdict"] == "wrong_answer"
            and (not require_eos or r["eos"] == "True")
            and all(r[flag] == "0" for flag in exclude)
            for r in pair["arms"][arm][:k]
        )
    )


def summarize(pairs, arm):
    rows = [r for pair in pairs for r in pair["arms"][arm]]
    counts = Counter(r["verdict"] for r in rows)
    per_task = defaultdict(list)
    for p in pairs:
        per_task[p["task"]].append(success(p, arm))
    macro = sum(sum(v) / len(v) for v in per_task.values()) / len(per_task)
    return dict(
        n=len(pairs),
        attempts=len(rows),
        at1=sum(success(p, arm, 1) for p in pairs),
        at5=sum(success(p, arm) for p in pairs),
        cumulative=[sum(success(p, arm, k) for p in pairs) for k in range(1, 6)],
        macro_at5=round(macro, 6),
        problems_any=sum(any(x) for x in per_task.values()),
        outcomes=dict(counts),
        valid=len(rows) - counts["invalid_input"],
        duplicate=sum(int(r["duplicate"]) for r in rows),
        no_eos=sum(r["eos"] == "False" for r in rows),
        # Diagnostics only. A capped answer remains eligible for the registered endpoint.
        valid_no_eos=sum(r["eos"] == "False" and r["verdict"] != "invalid_input" for r in rows),
        at5_only_eos=sum(success(p, arm, require_eos=True) for p in pairs),
        at5_strict=sum(
            success(p, arm, exclude=["qualification_input", "extra_cases"], require_eos=True) for p in pairs
        ),
        any_valid=sum(any(r["verdict"] != "invalid_input" for r in p["arms"][arm]) for p in pairs),
        valid_distinct=sum(r["verdict"] != "invalid_input" and r["duplicate"] == "0" for r in rows),
        extra_cases=sum(int(r["extra_cases"]) for r in rows),
        qualification_inputs=sum(int(r["qualification_input"]) for r in rows),
        at5_without_qualification_inputs=sum(success(p, arm, exclude=["qualification_input"]) for p in pairs),
        at5_without_extra_cases=sum(success(p, arm, exclude=["extra_cases"]) for p in pairs),
    )


def contrast(pairs, arm, control, k=5):
    cells = Counter()
    grouped = defaultdict(list)
    for p in pairs:
        x, y = success(p, arm, k), success(p, control, k)
        cells[x, y] += 1
        grouped[p["task"]].append(x - y)
    clusters = [(sum(row), len(row)) for _, row in sorted(grouped.items())]
    rng = random.Random(20261208)
    values = []
    for _ in range(10000):
        sample = rng.choices(clusters, k=len(clusters))
        values.append(sum(x for x, _ in sample) / sum(n for _, n in sample))
    values.sort()
    return dict(
        wins=cells[1, 0],
        losses=cells[0, 1],
        both=cells[1, 1],
        neither=cells[0, 0],
        delta_pp=round(100 * (cells[1, 0] - cells[0, 1]) / len(pairs), 2),
        paired_task_ci95_pp=[round(100 * values[j], 2) for j in (249, 9749)],
    )


def switches(pairs, first, second):
    """Exploratory replay only. Switch at the same fixed position for every program."""
    counts = []
    for n in range(6):
        rows = [dict(arms={"mixed": p["arms"][first][:n] + p["arms"][second][n:]}) for p in pairs]
        counts.append(
            dict(
                first_attempts=n,
                at5=sum(success(p, "mixed") for p in rows),
                strict=sum(
                    success(p, "mixed", exclude=["qualification_input", "extra_cases"], require_eos=True)
                    for p in rows
                ),
            )
        )
    return counts


def compute():
    trained = training()
    pairs = load()
    comparisons = [(a, b) for a in ("three", "one") for b in ARMS if b not in ("one", "three")]
    return dict(
        training=trained,
        attempts_sha256=sha256_file(LEDGER),
        tasks=len(set(p["task"] for p in pairs)),
        programs=len(pairs),
        models={a: summarize(pairs, a) for a in ARMS},
        primary_three_minus_one=contrast(pairs, "three", "one"),
        exploratory=dict(
            at1_three_minus_one=contrast(pairs, "three", "one", k=1),
            three_then_one=switches(pairs, "three", "one"),
            one_then_three=switches(pairs, "one", "three"),
        ),
        secondary={a + "_minus_" + b: contrast(pairs, a, b) for a, b in comparisons},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    result = compute()
    if args.write:
        save(METRICS, result)
    check(read(METRICS) == result, "Published metrics do not reproduce")
    print("Verified", result["programs"], "programs,", result["tasks"], "tasks")
    print(result["primary_three_minus_one"])
