"""Select unseen public programs before training. Only the Linux runner executes them."""

import argparse
import concurrent.futures
import json
import gzip
from pathlib import Path
import sys
import hashlib

from contracts import ROOT, oracle, same, InvalidInput, MULTI
from exclude import norm, task_id

sys.path.insert(0, str(ROOT.parent / "phase2"))
from mining import compact, canonical, sha, fingerprint  # noqa: E402
from replay import SYSTEM, SEP, CF  # noqa: E402
import judge_sandbox as sb  # noqa: E402

PART = "f99147aa9c010885556abb649716abf578ebf3cd3f64f2c05312985bc63e4789"
INDICES = [
    12,
    18,
    51,
    76,
    77,
    82,
    110,
    126,
    134,
    145,
    158,
    165,
    172,
    176,
    177,
    197,
    251,
    252,
    253,
    275,
    305,
    317,
    352,
    359,
    368,
    374,
    377,
    378,
    400,
    409,
    413,
    417,
    437,
    439,
    446,
    449,
    451,
    452,
    456,
    457,
    474,
    482,
    551,
    568,
    583,
]
CAP = 48
PER_TASK = 2


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def project(path):
    import pyarrow.parquet as pq

    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == PART, "Wrong shard")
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
    for b in pq.ParquetFile(path).iter_batches(batch_size=4, columns=cols, use_threads=False):
        for j in range(len(b)):
            if i in INDICES:
                task = compact(i, b.slice(j, 1).to_pylist()[0])
                check(task["source"] == "Codeforces" and len(task["tests"]) >= 2, "Missing tests")
                task.pop("gold")
                task["bugs"] = task["bugs"][:CAP]
                tasks.append(task)
            i += 1
    return tasks


def verify(tasks):
    check([r["index"] for r in tasks] == INDICES, "Candidate tasks changed")
    for r in tasks:
        for _, raw, expected in r["tests"]:
            check(
                same(r["task"], oracle(r["task"], raw), expected),
                "Independent oracle disagrees: " + r["task"],
            )
    return fingerprint(tasks)


def pool(tasks, history=None):
    if history is None:
        blocked = json.loads(gzip.decompress((ROOT / "prior.json.gz").read_bytes()))
    else:
        blocked = read(history)
    old = set(blocked["solutions"])
    names = set(blocked["tasks"])
    desc = set(blocked["statements"])
    seen = set()
    for r in tasks:
        check(task_id(r["task"]) not in names and sha(norm(r["statement"])) not in desc, "Old task")
        names.add(task_id(r["task"]))
        desc.add(sha(norm(r["statement"])))
        for _, src in r["bugs"]:
            key = sha(src.strip())
            check(key not in old and key not in seen, "Duplicate program")
            seen.add(key)
    return dict(
        projection_sha256=verify(tasks),
        exclusions_sha256=fingerprint(blocked),
        previous={k: len(v) for k, v in blocked.items()},
        candidates=len(seen),
        checks=sum(len(r["tests"]) for r in tasks),
        indices=INDICES,
        per_task=PER_TASK,
        max_candidates=CAP,
        shard_sha256=PART,
    )


def frozen(path):
    tasks = read(path)
    check(pool(tasks) == read(ROOT / "pool.json"), "Projection or exclusions changed")
    return tasks


def compare(task, src, inputs, settings):
    planned = []
    outcomes = []
    for i, raw in enumerate(inputs):
        row = {"stdin_sha256": sha(raw), "verdict": "invalid_input"}
        try:
            expected = oracle(task["task"], raw)
        except InvalidInput:
            pass
        else:
            row["expected_sha256"] = sha(expected)
            planned.append((i, expected))
        outcomes.append(row)
    if not planned:
        return outcomes

    def execute():
        results = [r.copy() for r in outcomes]
        with sb.open_box(settings, task["cpu"], task["mb"] * 1024**2, len(planned) + 1) as box:
            check(sb.observe(box, "build", src.encode())["verdict"] == "success", "Build failed")
            for i, expected in planned:
                ans = sb.observe(box, "run", inputs[i].encode())
                status = ans["verdict"]
                if status == "success":
                    status = (
                        "match"
                        if "stdout_b64" not in ans and same(task["task"], ans["stdout"], expected)
                        else "wrong_answer"
                    )
                    if "stdout_b64" in ans:
                        status = "non_utf8"
                row = results[i]
                row.update(verdict=status, stdout_sha256=sha(ans["stdout"]))
                row.update(
                    {key: ans["metrics"].get(key) for key in ["exit_code", "signal", "stdout_truncated"]}
                )
        return {"rows": results}

    rec = sb.retry_infrastructure(execute, 2)
    check("rows" in rec, "Linux infrastructure failed")
    return rec["rows"]


def qualify(task, settings):
    inputs = [x for _, x, _ in task["tests"]]
    selected = []
    attempts = []
    for i, src in task["bugs"]:
        try:
            records = compare(task, src, inputs, settings)
        except ValueError as exc:
            if str(exc) != "Build failed":
                raise
            records = []
        verdicts = [r["verdict"] for r in records]
        attempts.append(dict(program=i, code_sha256=sha(src), verdicts=verdicts))
        if set(verdicts) == {"match", "wrong_answer"} and len(verdicts) == len(inputs):
            selected.append(dict(program=i, code_sha256=sha(src), evidence=records))
        if len(selected) == PER_TASK:
            break
    print(task["task"], "inspected", len(attempts), "qualified", len(selected), flush=True)
    return dict(task=task["task"], index=task["index"], checked=attempts, selected=selected)


def candidates(tasks, evidence):
    check(evidence["projection_sha256"] == verify(tasks), "Wrong source")
    pairs = []
    for task, record in zip(tasks, evidence["tasks"], strict=True):
        key = task["task"]
        check((task["index"], key) == (record["index"], record["task"]), "Task mismatch")
        attempts = record["checked"]
        check(0 < len(attempts) <= len(task["bugs"]), "Missing qualifications")
        eligible = []
        for (i, src), trial in zip(task["bugs"][: len(attempts)], attempts, strict=True):
            check(trial["code_sha256"] == sha(src) and i == trial["program"], "Unexpected candidate order")
            if set(trial["verdicts"]) == {"match", "wrong_answer"} and len(trial["verdicts"]) == len(
                task["tests"]
            ):
                eligible.append(trial)
        check(
            len(eligible) <= PER_TASK and (len(eligible) == PER_TASK or len(attempts) == len(task["bugs"])),
            "Premature stop",
        )
        for trial, pick in zip(eligible, record["selected"], strict=True):
            i = trial["program"]
            src = dict(task["bugs"])[i]
            check(pick["program"] == i and pick["code_sha256"] == sha(src), "Wrong program")
            check(trial["verdicts"] == [r["verdict"] for r in pick["evidence"]], "Invalid qualification")
            for (_, text, _), row in zip(task["tests"], pick["evidence"], strict=True):
                check(
                    row["stdin_sha256"] == sha(text)
                    and row["expected_sha256"] == sha(oracle(key, text))
                    and row["exit_code"] == 0
                    and not row["signal"]
                    and not row["stdout_truncated"],
                    "Bad evidence",
                )
            messages = [
                dict(role="system", content=SYSTEM + (CF if key in MULTI else "")),
                dict(role="user", content="Problem statement:\n" + task["statement"] + SEP + src),
            ]
            pair_id = "cf-new/" + key + "/" + sha(src)
            pairs.append(dict(pair_id=pair_id, task=key, program=i, messages=messages))
    check(len({r["pair_id"] for r in pairs}) == len(pairs) > 0, "Empty or duplicate cohort")
    return pairs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("op", choices=["extract", "qualify", "lock", "rebuild"])
    cli.add_argument("src", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--exclude", type=Path)
    cli.add_argument("--evidence", type=Path)
    args = cli.parse_args()
    if args.op == "extract":
        tasks = project(args.src)
        check(pool(tasks, args.exclude) == read(ROOT / "pool.json"), "Bad projection or exclusions")
        args.out.write_text(canonical(tasks))
        print(len(tasks), "contracts verified")
        return
    tasks = frozen(args.src)
    if args.op == "qualify":
        cfg = sb.preflight()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            data = list(executor.map(lambda t: qualify(t, cfg), tasks))
        save(args.out, dict(projection_sha256=verify(tasks), image=cfg["image"], tasks=data))
        return
    path = ROOT / "qualification.json"
    evidence = read(args.evidence if args.op == "lock" else path)
    rows = candidates(tasks, evidence)
    meta = dict(
        tasks=len(set(r["task"] for r in rows)),
        programs=len(rows),
        prompts_sha256=fingerprint(rows),
        evidence_sha256=fingerprint(evidence),
    )
    if args.op == "lock":
        check(not path.exists() or read(path) == evidence, "Already frozen")
        save(path, evidence)
        save(ROOT / "frozen.json", meta)
    check(meta == read(ROOT / "frozen.json"), "Changed holdout")
    save(args.out, rows)
    print(meta)


if __name__ == "__main__":
    main()
