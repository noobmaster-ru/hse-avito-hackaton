"""Freeze a Codeforces transfer cohort from the published TestCase-Eval Fault Exposure split."""
import argparse
import collections
import hashlib
import json
import re
import tempfile
from pathlib import Path

from model_io import CONFIG, fingerprint, read_rows, sha256_file
from prepare_pairs import encode_pair
from validators import InputLines, InvalidInput, outputs_equal

RELEASE = {
    "problem": "b5cc0cc4589f5e38c1b010c24a4c5f513009278e",
    "submission_lite": "96affb6b416002ed36bab881834e38a8c07b0647",
}
PARQUET = "data/train-00000-of-00001.parquet"
PYTHON = {"Python 3", "PyPy 3", "PyPy 3-64"}
PREFIX = "Problem statement:\n"
SEPARATOR = "\n\nProposed Python solution:\n"


def monument(lines):
    n = lines.integer(1, 50)
    heights = lines.integers(n, 1, n)
    if any(a < b for a, b in zip(heights, heights[1:])):
        raise InvalidInput("heights must be non-increasing")
    return n - max(collections.Counter(heights).values())


def twice(lines):
    n = lines.integer(1, 20)
    counts = collections.Counter(lines.integers(n, 1, n))
    return sum(count // 2 for count in counts.values())


def seats(lines):
    capacity, first, second, flexible = lines.integers(4, 1, 10**8)
    reserved = min(first, capacity) + min(second, capacity)
    return min(2 * capacity, reserved + flexible)


def mex_destruction(lines):
    n = lines.integer(1, 50)
    lines.word_count += n
    if lines.word_count > 500:
        raise InvalidInput("sum of array lengths exceeds 500")
    values = lines.integers(n, 0, 100)
    # Each nonzero run can be replaced by zero. Two operations also
    # suffice globally: replace the entire array, then its lone nonzero.
    starts = sum(x != 0 and prev == 0 for prev, x in zip([0] + values, values))
    return min(2, starts)


def olympiad(lines):
    n = lines.integer(1, 100)
    first = lines.integers(n, 1, 100)
    second = lines.integers(n, 1, 100)
    return first[-1] + sum(max(0, a - b) for a, b in zip(first, second[1:]))


def journey(lines):
    target, a, b, c = lines.integers(4, 1, 10**9)
    if max(a, b, c) > 10**6:
        raise InvalidInput("daily distance exceeds 1000000")
    cycles, rem = divmod(target - 1, a + b + c)
    return 3 * cycles + 1 + (rem >= a) + (rem >= a + b)


# The ID names the underlying statement at codeforces.com/problemset/problem/<contest>/<index>.
ORACLES = {"CF-2031A": (1000, monument), "CF-2037A": (500, twice), "CF-2044C": (10000, seats),
           "CF-2049A": (200, mex_destruction), "CF-2051A": (1000, olympiad), "CF-2051B": (10000, journey)}
SUPPORTED_IDS = frozenset(ORACLES)


def expected_output(problem_id, stdin):
    """Validate the complete contest input, including its leading test count."""
    limit, solve = ORACLES[problem_id]
    lines = InputLines(stdin)
    count = lines.integer(1, limit)
    answers = [str(solve(lines)) for _ in range(count)]
    lines.finish()
    return "\n".join(answers) + "\n"


def outputs_match(expected, actual):
    # All six contracts require a single integer per case.
    return outputs_equal("numeric", actual, expected)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_exclusions(frozen_dir):
    """Keep the transfer data disjoint from all frozen AtCoder arms by exact source and statement."""
    code_hashes, statements, input_hashes = set(), set(), {}
    for name in ("train.jsonl", "validation.jsonl", "test_prompts.jsonl"):
        path = frozen_dir / name
        input_hashes[name] = sha256_file(path)
        for row in read_rows(path):
            msg = row["messages"][1]
            statement, sep, code = msg["content"].partition(SEPARATOR)
            if msg["role"] != "user" or not statement.startswith(PREFIX) or not sep or not code.strip():
                raise ValueError(f"Unrecognized AtCoder prompt in {path} at {row['pair_id']}")
            code_hashes.add(sha(code))
            statements.add(sha(" ".join(statement.removeprefix(PREFIX).split())))
    return code_hashes, statements, input_hashes


def public_cases(problem, pid):
    samples = []
    for stdin, stdout in problem["examples"]:
        if not outputs_match(expected_output(pid, stdin), stdout):
            raise ValueError(f"Public sample disagrees with the transfer oracle for {pid}")
        samples.append({"stdin": stdin, "stdout": stdout})
    if not samples:
        raise ValueError(f"Missing public samples for {pid}")
    return samples


def prepare(problems, submissions, tokenizer, out, per_problem, exclusions, source_hashes):
    """Build both model and judge views before any model generation."""
    if per_problem < 1:
        raise ValueError("--per-problem must be positive")
    out = out.resolve()
    if out.exists() or out.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Choose a fresh output directory outside Git")
    prior_code, prior_statements, tricky_hashes = exclusions
    catalogue = {}
    for row in problems:
        pid = "CF-" + row["problem_id"]
        if pid not in SUPPORTED_IDS:
            continue
        if pid in catalogue:
            raise ValueError(f"Duplicate upstream problem {pid}")
        if (type(row["time_limit_ms"]) is not int or row["time_limit_ms"] <= 0
                or type(row["memory_limit_mb"]) is not int or row["memory_limit_mb"] <= 0):
            raise ValueError(f"Missing contest limits for {pid}")
        statement = row["prompt"]
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError(f"Missing statement for {pid}")
        catalogue[pid] = (row, public_cases(row, pid))
    if set(catalogue) != SUPPORTED_IDS:
        raise ValueError(f"Pinned problem inventory missing {sorted(SUPPORTED_IDS - catalogue.keys())}")

    counts = {pid: collections.Counter() for pid in catalogue}
    eligible = collections.defaultdict(list)
    for sub in submissions:
        pid = "CF-" + sub["problem_id"]
        if pid not in catalogue:
            continue
        count = counts[pid]
        count["source_rows"] += 1
        if sub["type"] != "wrong_submission" or sub["language"] not in PYTHON:
            continue
        verdict = re.fullmatch(r"WRONG_ANSWER on test ([1-9][0-9]*)", sub["verdict"])
        if not verdict or int(verdict[1]) <= 1:
            continue
        count["python_wa_after_test_one"] += 1
        problem, samples = catalogue[pid]
        sid, code = sub["id"], sub["source"]
        if type(sid) is not int or sid <= 0:
            raise ValueError(f"Invalid submission ID for {pid}")
        if not isinstance(code, str) or not code.strip():
            count["empty_source"] += 1
            continue
        digest = sha(code)
        if digest in prior_code or sha(" ".join(problem["prompt"].split())) in prior_statements:
            count["atcoder_overlap"] += 1
            continue
        pair = {"pair_id": f"{pid}-{sid}", "problem_id": pid, "split": "test", "code": code,
                "code_sha256": digest, "cpu_seconds": problem["time_limit_ms"] / 1000,
                "memory_bytes": problem["memory_limit_mb"] * 2**20, "public_tests": samples,
                "provenance": {"dataset": "TestCase-Eval/submission_lite", "revision": RELEASE["submission_lite"],
                               "submission_id": sid, "problem_url": problem["url"], "language": sub["language"],
                               "verdict": sub["verdict"]}}
        try:
            prompt, reason = encode_pair({**pair, "statement": problem["prompt"]}, tokenizer)
        except ValueError as exc:
            prompt, reason = None, str(exc)
        if reason:
            count["prompt_rejected: " + reason] += 1
            continue
        order = fingerprint([CONFIG["seed"], pid, sid])
        eligible[pid].append((order, pair, prompt))

    picked, prompts, seen_ids, seen_code = [], [], set(), set()
    for pid in sorted(catalogue):
        for _, pair, prompt in sorted(eligible[pid], key=lambda x: x[0]):
            if pair["pair_id"] in seen_ids:
                raise ValueError(f"Duplicate upstream submission ID {pair['pair_id']}")
            seen_ids.add(pair["pair_id"])
            if pair["code_sha256"] in seen_code:
                counts[pid]["duplicate_source"] += 1
                continue
            if counts[pid]["selected"] == per_problem:
                counts[pid]["over_cap"] += 1
                continue
            seen_code.add(pair["code_sha256"])
            counts[pid]["selected"] += 1
            picked.append(pair)
            prompts.append(prompt)
    if not picked:
        raise ValueError(f"Empty transfer cohort after exclusions: {counts}")
    manifest = {"cohort": "TestCase-Eval Fault Exposure: fixed six-problem Python WA subset",
                "input_format": "raw stdin with leading number of cases", "split": "test",
                "sampling": "SHA256 of seed, problem ID, submission ID; unique source; per-problem cap",
                "seed": CONFIG["seed"], "per_problem": per_problem, "selected": len(picked),
                "source_revisions": RELEASE, "source_parquet_sha256": source_hashes,
                "tokenizer_revision": CONFIG["base"]["revision"], "template_sha256": fingerprint(tokenizer.chat_template),
                "script_sha256": sha256_file(Path(__file__)), "atcoder_sha256": tricky_hashes,
                "filter": "Python 3/PyPy 3; Codeforces WRONG_ANSWER on test k with k>1",
                "counts_by_problem": counts, "included_problems": sorted({r["problem_id"] for r in picked})}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        hashes = {}
        for name, rows in (("test_pairs.jsonl", picked), ("test_prompts.jsonl", prompts)):
            path = stage / name
            with path.open("x", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            hashes[name] = sha256_file(path)
        manifest["outputs_sha256"] = hashes
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trickybugs-dir", type=Path, required=True)
    parser.add_argument("--per-problem", type=int, default=10)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    verified = read_exclusions(args.trickybugs_dir)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["base"]["repo"], revision=CONFIG["base"]["revision"],
                                              trust_remote_code=False, cache_dir=args.cache_dir)
    paths = {name: Path(hf_hub_download("TestCase-Eval/" + name, PARQUET, revision=revision,
                                        repo_type="dataset", cache_dir=args.cache_dir))
             for name, revision in RELEASE.items()}
    task_ids = [key.removeprefix("CF-") for key in sorted(ORACLES)]
    filters = [("problem_id", "in", task_ids)]
    result = prepare(pq.read_table(paths["problem"], filters=filters).to_pylist(),
                     pq.read_table(paths["submission_lite"], filters=filters).to_pylist(),
                     tokenizer, args.out, args.per_problem, verified,
                     {name: sha256_file(path) for name, path in paths.items()})
    print(json.dumps({pid: c.get("selected", 0) for pid, c in result["counts_by_problem"].items()}))


if __name__ == "__main__":
    main()
