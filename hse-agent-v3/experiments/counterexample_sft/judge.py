"""Mine target stdin and independently evaluate blind generations on a designated Linux judge."""
import argparse
import collections
import contextlib
import fcntl
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from judge_sandbox import HARNESS, InfrastructureError, observe, open_box, preflight, retry_infrastructure
from validators import InvalidInput, judge_input, outputs_equal, split_cases, supported_ids


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_line(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def save_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as temp:
        write_line(temp, data)
    os.replace(temp.name, path)


@contextlib.contextmanager
def output_file(path):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as temp:
        try:
            yield temp
        except BaseException:
            Path(temp.name).unlink(missing_ok=True)
            raise
    os.replace(temp.name, path)


@contextlib.contextmanager
def run_dir(args, settings):
    root = args.out.resolve()
    if root.is_relative_to(HARNESS.parent):
        raise ValueError("Choose --out outside the source repository for raw artifacts.")
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scripts = [Path(__file__), Path(__file__).with_name("judge_sandbox.py"), Path(__file__).with_name("validators.py"),
                   HARNESS / "harness/runtime/sandbox.py"]
        config = {k: v for k, v in vars(args).items() if k != "out"}
        for k, v in config.items():
            if isinstance(v, Path):
                config[k] = {"sha256": file_digest(v)}
        checker = {"settings": settings, "files": {p.name: file_digest(p) for p in scripts}}
        checker_hash = digest(json.dumps(checker, sort_keys=True).encode())
        manifest = {"arguments": config, **checker, "judge_sha256": checker_hash}
        state = root / "judge_config.json"
        if state.exists() and json.loads(state.read_bytes()) != manifest:
            raise ValueError("Different input, settings, sandbox image or checker. Use a fresh output directory.")
        if not state.exists() and any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Output directory is already in use.")
        save_json(state, manifest)
        (root / "observations").mkdir(exist_ok=True)
        yield root, checker_hash


def checkpoint(root, key, action, retries):
    path = root / "observations" / (digest(key.encode()) + ".json")
    old = json.loads(path.read_bytes()) if path.exists() else None
    if old and old["verdict"] != "infrastructure_error":
        return old
    row = retry_infrastructure(action, retries)
    if old:
        row["infrastructure_history"] = old["infrastructure_history"] + row["infrastructure_history"]
    row["key"] = key
    save_json(path, row)
    return row


def validated_test(task_id, test, source, index):
    expected = judge_input(task_id, test["stdin"])
    if not outputs_equal(task_id, test["stdout"], expected):
        raise ValueError(f"{source}[{index}] oracle disagrees with supplied output")
    return {"stdin": test["stdin"], "expected": expected, "dataset_stdout": test["stdout"],
            "source": source, "index": index}


def input_hash(stdin):
    return digest(" ".join(stdin.split()).encode())


def qualify_tests(task, max_tests):
    task_id = task["problem_id"]
    if task_id not in supported_ids():
        raise ValueError("unsupported_validator")
    cpu = task.get("cpu_seconds")
    memory = task.get("memory_bytes")
    if type(cpu) not in (int, float) or not math.isfinite(cpu) or cpu <= 0 or type(memory) is not int or memory <= 0:
        raise ValueError("missing_or_invalid_contest_limits")
    if not task["public_tests"]:
        raise ValueError("no_public_tests")
    public = [validated_test(task_id, t, "public", i) for i, t in enumerate(task["public_tests"])]
    seen = {input_hash(t["stdin"]) for t in public}
    for t in public:
        seen.update(input_hash(single) for single, _ in split_cases(task_id, t["stdin"]))
    eligible = []
    skipped = collections.Counter()
    for i, t in enumerate(task["additional_tests"]):
        tokens = input_hash(t["stdin"])
        if tokens in seen:
            skipped["duplicate_or_public"] += 1
            continue
        seen.add(tokens)
        eligible.append((len(t["stdin"].encode()), i, t))
    # Prefer compact witness labels, and cap work before running submissions.
    eligible.sort(key=lambda item: (item[0], item[1]))
    checked = []
    for pos, (_, i, t) in enumerate(eligible):
        if len(checked) >= max_tests:
            skipped["over_test_cap"] += len(eligible) - pos
            break
        try:
            checked.append(validated_test(task_id, t, t.get("source", "additional"), t.get("index", i)))
        except InvalidInput as err:
            skipped["invalid_extra: " + str(err)] += 1
    if not checked:
        raise ValueError("no_extra_tests_distinct_from_public")
    singles = []
    for original in checked:
        output_tokens = iter(original["dataset_stdout"].split())
        for case_index, (stdin, expected) in enumerate(split_cases(task_id, original["stdin"])):
            # Use only true subcases of qualified dataset inputs, preserving
            # the case's own corresponding output tokens and dataset index.
            if case_index >= max_tests * 4:
                break
            label = " ".join(itertools.islice(output_tokens, len(expected.split())))
            fingerprint = input_hash(stdin)
            if fingerprint in seen:
                continue
            if not outputs_equal(task_id, label, expected):
                raise ValueError("subcase decomposition conflicts with dataset output")
            seen.add(fingerprint)
            singles.append({**original, "stdin": stdin, "dataset_stdout": label, "expected": expected,
                            "case_index": case_index})
    # Reserve part of the budget for intact multi-case tests (stateful bugs).
    singles.sort(key=lambda t: len(t["stdin"].encode()))
    n_single = min(len(singles), max_tests - max(1, max_tests // 4))
    chosen = singles[:n_single] + checked[:max_tests - n_single]
    chosen.sort(key=lambda t: len(t["stdin"].encode()))
    skipped["unselected_distinct_subcases"] += len(singles) - n_single
    skipped["unselected_intact_for_subcases"] += len(checked) - (len(chosen) - n_single)
    return public, chosen, dict(skipped)


def compare(box, problem_id, test):
    outcome = observe(box, "run", test["stdin"].encode())
    if outcome["verdict"] == "success":
        match = "stdout_b64" not in outcome and outputs_equal(problem_id, outcome["stdout"], test["expected"])
        outcome["verdict"] = "match" if match else "wrong_answer"
    return outcome


def mine_solution(task, code, tests, settings):
    public, additional = tests
    with open_box(settings, task["cpu_seconds"], task["memory_bytes"], len(public) + len(additional)) as box:
        build = observe(box, "build", code.encode())
        result = {"environment": box.metadata, "build": build, "public": [], "additional": []}
        if build["verdict"] != "success":
            return {**result, "verdict": build["verdict"]}
        for test in public:
            got = compare(box, task["problem_id"], test)
            result["public"].append({**test, **got})
            if got["verdict"] != "match":
                return {**result, "verdict": "public_" + got["verdict"]}
        for test in additional:
            got = compare(box, task["problem_id"], test)
            result["additional"].append({**test, **got})
            if got["verdict"] == "wrong_answer":
                return {**result, "verdict": "verified"}
        return {**result, "verdict": "no_witness_in_budget"}


def mine(args, root, settings, checker_hash):
    summary = collections.Counter()
    tasks_seen = set()
    with output_file(root / "pairs.jsonl") as pairs, output_file(root / "selection.jsonl") as selection:
        for task in records(args.tasks):
            tid = task["problem_id"]
            if tid in tasks_seen:
                raise ValueError(f"Duplicate task ID in frozen inventory: {tid}")
            tasks_seen.add(tid)
            counts = collections.Counter()
            detail = {"problem_id": tid, "split": task["split"]}
            try:
                public, additional, skipped = qualify_tests(task, args.max_tests)
            except (InvalidInput, ValueError) as err:
                summary["tasks_excluded"] += 1
                write_line(selection, {**detail, "reason": str(err)})
                continue
            detail.update(skipped_tests=skipped, public_tests=len(public), additional_tests=len(additional))
            unique = {}
            for solution in task["solutions"]:
                key = digest(solution["code"].encode())
                if key in unique:
                    counts["duplicate_source"] += 1
                else:
                    unique[key] = solution
            for number, (key, solution) in enumerate(sorted(unique.items())):
                if counts["verified"] >= args.per_task or number >= args.max_solutions:
                    counts["over_solution_budget"] += len(unique) - number
                    break
                code = solution["code"]
                pair_id = tid + "-" + key
                row = checkpoint(root, pair_id,
                                 lambda: mine_solution(task, code, (public, additional), settings), args.retries)
                counts[row["verdict"]] += 1
                summary["infrastructure_failures"] += len(row["infrastructure_history"])
                summary["infrastructure_unresolved"] += int(row["verdict"] == "infrastructure_error")
                if row["verdict"] == "verified":
                    witness = row["additional"][-1]
                    pair = {**detail, "pair_id": pair_id, "statement": task["statement"], "code": code,
                            "solution_index": solution["index"], "stdin": witness["stdin"],
                            "expected": witness["expected"], "stdout": witness["stdout"],
                            "cpu_seconds": task["cpu_seconds"], "memory_bytes": task["memory_bytes"],
                            "provenance": task.get("provenance", {}), "witness_source": witness["source"],
                            "witness_index": witness["index"], "code_sha256": key,
                            "witness_case_index": witness.get("case_index"),
                            "judge_sha256": checker_hash,
                            "evidence": "observations/" + digest(pair_id.encode()) + ".json"}
                    write_line(pairs, pair)
            summary["tasks_qualified"] += 1
            summary["verified_" + task["split"]] += counts["verified"]
            if counts["verified"]:
                summary["tasks_with_pairs_" + task["split"]] += 1
            write_line(selection, {**detail, "counts": dict(counts)})
    return dict(summary)


def score_one(pair, candidate, settings):
    stdin = candidate["stdin"]
    try:
        expected = judge_input(pair["problem_id"], stdin)
    except InvalidInput as err:
        return {"valid": False, "verdict": "invalid_input", "detail": str(err)}
    with open_box(settings, pair["cpu_seconds"], pair["memory_bytes"], 1) as box:
        build = observe(box, "build", pair["code"].encode())
        if build["verdict"] != "success":
            # The frozen pair previously built successfully in the same image.
            raise InfrastructureError("Previously verified submission failed to build: " + build["verdict"])
        outcome = compare(box, pair["problem_id"], {"stdin": stdin, "expected": expected})
        return {**outcome, "valid": True, "expected": expected, "environment": box.metadata}


def score(args, root, settings, checker_hash):
    pairs = {}
    for pair in records(args.pairs):
        if pair["pair_id"] in pairs:
            raise ValueError("Duplicate pair in evaluation manifest")
        if pair.get("judge_sha256") != checker_hash:
            raise ValueError("Judge does not match the one that qualified the frozen pair.")
        pairs[pair["pair_id"]] = pair
    seen = set()
    summary = collections.Counter()
    with output_file(root / "scored.jsonl") as scored:
        for candidate in records(args.candidates):
            pid = candidate["pair_id"]
            pair = pairs[pid]
            key = (candidate["model"], pid, candidate["attempt"])
            if key in seen:
                raise ValueError(f"Duplicate generation {key}")
            seen.add(key)
            row = checkpoint(root, json.dumps(key), lambda: score_one(pair, candidate, settings), args.retries)
            summary[row["verdict"]] += 1
            summary["infrastructure_failures"] += len(row["infrastructure_history"])
            summary["infrastructure_unresolved"] += int(row["verdict"] == "infrastructure_error")
            write_line(scored, {**candidate, **row, "problem_id": pair["problem_id"], "split": pair["split"],
                                "judge_sha256": checker_hash})
    return dict(summary)


def audit(args):
    """Audit supplied public/extra tests and the local oracle without executing any submission."""
    out = args.out.resolve()
    if out.is_relative_to(HARNESS.parent):
        raise ValueError("Choose --out outside the source repository.")
    if out.exists():
        raise ValueError("Choose a fresh JSONL output path.")
    out.parent.mkdir(exist_ok=True, parents=True)
    stats = collections.Counter()
    with output_file(out) as audit_file:
        for task in records(args.tasks):
            row = {"problem_id": task["problem_id"], "split": task["split"],
                   "submissions_executed": 0, "source_python_solutions": len(task["solutions"])}
            try:
                public, extra, skipped = qualify_tests(task, args.max_tests)
            except (InvalidInput, ValueError) as err:
                stats["excluded_tasks"] += 1
                row.update(qualified=False, reason=str(err))
            else:
                stats["qualified_tasks"] += 1
                stats["source_python_solutions"] += len(task["solutions"])
                row.update(qualified=True, public_tests=len(public), eligible_extra=len(extra), skipped_tests=skipped,
                           first_eligible_extra=extra[0])
            write_line(audit_file, row)
    print(json.dumps(stats, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    auditor = commands.add_parser("audit", help="trusted oracle only; runs on a Mac")
    auditor.add_argument("--tasks", type=Path, required=True)
    auditor.add_argument("--max-tests", type=int, default=64)
    auditor.add_argument("--out", type=Path, required=True, help="new raw JSONL artifact")
    miner = commands.add_parser("mine")
    miner.add_argument("--tasks", type=Path, required=True)
    miner.add_argument("--max-tests", type=int, default=64)
    miner.add_argument("--max-solutions", type=int, default=100)
    miner.add_argument("--per-task", type=int, default=30)
    scorer = commands.add_parser("score")
    scorer.add_argument("--pairs", type=Path, required=True)
    scorer.add_argument("--candidates", type=Path, required=True)
    for sub in (miner, scorer):
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()
    if getattr(args, "retries", 0) < 0 or any(v <= 0 for k, v in vars(args).items() if k in {"per_task", "max_tests", "max_solutions"}):
        parser.error("budgets must be positive; retries can be zero")
    if args.command == "audit":
        audit(args)
        return 0
    try:
        settings = preflight()
        with run_dir(args, settings) as (root, checker_hash):
            operation = mine if args.command == "mine" else score
            summary = operation(args, root, settings, checker_hash)
            save_json(root / "summary.json", summary)
    except InfrastructureError as err:
        parser.exit(2, f"{err}\n")
    print(json.dumps(summary, sort_keys=True))
    return int(bool(summary.get("infrastructure_unresolved")))


if __name__ == "__main__":
    sys.exit(main())
