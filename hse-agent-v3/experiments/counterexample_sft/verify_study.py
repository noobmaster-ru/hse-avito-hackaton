"""Verify the raw evidence locally, then emit a code-free per-attempt table.

This step is performed by the author with the original archives. The public
analysis (study/analyze.py) works from the resulting CSV without those archives.
"""

import argparse
import csv
import json
from pathlib import Path

import benchmark_score as bs
import hosted_judge as hj
import judge
import report
from model_io import attempt_seed

FIELDS = [
    "problem_id",
    "pair_sha256",
    "model",
    "attempt",
    "seed",
    "verdict",
    "stdin_sha256",
    "expected_sha256",
    "stdout_sha256",
    "exit_code",
    "signal",
    "stdout_truncated",
]


def verify_platform(root, dataset, groups, data):
    summary = data["summary"]
    bs.require(summary["status"] == "complete" and not data["excluded"], "Missing qualifications")
    bs.require(
        summary["pending_slots"] == 0 and not summary["qualification_infrastructure_failures"],
        "Missing final scores or qualification errors",
    )
    prompts = root / dataset / "test_prompts.jsonl"
    pairs = bs.read_pairs(root / dataset / "test_pairs.jsonl", prompts)
    bs.require(len(pairs) == summary["pairs"], "Cohort size changed")
    bs.require(set(summary["arms"]) == set(groups[dataset]), "Unexpected arm list")
    observed = {}
    for row in data["rows"]:
        key = (row["pair_sha256"], row["model"], row["attempt"])
        bs.require(key not in observed and row["verdict"] in report.TERMINAL, "Duplicate or incomplete score")
        observed[key] = row

    for arm in groups[dataset]:
        path = root / "samples" / dataset / (arm + ".jsonl")
        _, samples = bs.read_arm(path, arm, pairs, judge.file_digest(prompts))
        for (pair_id, i), sample in samples.items():
            task = pairs[pair_id]
            row = observed.pop((bs.text_digest(pair_id), arm, i))
            bs.require(
                row["seed"] == attempt_seed(pair_id, i) and row["problem_id"] == task["problem_id"],
                "Mismatched problem/attempt",
            )
            bs.require(row["stdin_sha256"] == bs.text_digest(sample["stdin"]), "Generated input changed")
            oracle = bs.resolve_oracle(task, include_extra=True)
            try:
                want = oracle.expected(sample["stdin"])
            except ValueError:
                bs.require(
                    row["verdict"] == "invalid_input" and "expected_sha256" not in row, "Validity discrepancy"
                )
            else:
                bs.require(
                    row["verdict"] != "invalid_input" and row["expected_sha256"] == bs.text_digest(want),
                    "Reference answer discrepancy",
                )
            if row["verdict"] in {"match", "wrong_answer"}:
                bs.require(
                    row["exit_code"] == 0
                    and not row["signal"]
                    and not row["stdout_truncated"]
                    and len(row["stdout_sha256"]) == 64,
                    "Non-normal termination",
                )
                if row["verdict"] == "wrong_answer":
                    bs.require(row["expected_sha256"] != row["stdout_sha256"], "Identical output called WA")
            yield {k: row.get(k) for k in FIELDS}
    bs.require(not observed, "Extra scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "remote", "local-verdicts", "remote-verdicts", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    evidence = []
    runtimes = []
    versions = {}
    for label, root, groups, artifact in [
        ("local", args.local, hj.ARMS, args.local_verdicts),
        ("remote", args.remote, hj.NEXT_ARMS, args.remote_verdicts),
    ]:
        bs.require(
            hj.validate({n: (root / n).read_bytes().decode() for n in hj.filenames(groups)}) == groups,
            "Unexpected manifest",
        )
        hj.check_inputs(root, groups)
        raw = hj.read(artifact)
        versions[label] = {
            "verdicts_sha256": judge.file_digest(artifact),
            "image": raw["runtime"],
            "platforms": {},
        }
        for ds, block in raw["platforms"].items():
            evidence.extend(verify_platform(root, ds, groups, block))
            cfg = block["judge_config"]
            s = block["summary"]
            code = {**cfg["files"], **cfg["settings"]["sources"]}
            runtime = cfg["settings"]["runtime"].copy()
            bs.require(runtime.pop("image") == raw["runtime"], "Inconsistent image")
            runtimes.append(runtime)
            versions[label]["platforms"][ds] = {
                "code": code,
                "judge_sha256": s["judge_sha256"],
                "infrastructure_retries": sum(a["infrastructure_failures"] for a in s["arms"].values()),
                "excluded": len(block["excluded"]),
                "qualified": s["pairs"],
                "runtime": runtime,
            }
    bs.require(all(r == runtimes[0] for r in runtimes), "Different execution limits")
    for ds in hj.ARMS:
        a, b = [versions[k]["platforms"][ds]["code"] for k in ("local", "remote")]
        # Only the single-arm CLI and summary writer changed between launches.
        for key in set(a) | set(b):
            if key not in {"benchmark_score.py", "report.py"}:
                bs.require(a[key] == b[key], "Oracle or sandbox revision changed")
    bs.require(len(evidence) == 1260, "Unexpected number of observed attempts")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "attempts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(evidence, key=lambda r: tuple(r[k] for k in FIELDS[:4])))
    versions["attempts_sha256"] = judge.file_digest(args.out / "attempts.csv")
    (args.out / "provenance.json").write_text(json.dumps(versions, indent=2, sort_keys=True) + "\n")
    print("Verified", len(evidence), "attempts and all candidate and oracle hashes.")


if __name__ == "__main__":
    main()
