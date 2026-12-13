"""Freeze an inventory of supported Codeforces tasks from local CodeContests parquet shards."""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from validators import supported_ids


DATASET = "deepmind/code_contests"
IDENTITY = ["source", "cf_contest_id", "cf_index"]
PAYLOAD = ["name", "description", "public_tests", "private_tests", "generated_tests",
           "incorrect_solutions", "time_limit", "memory_limit_bytes", "input_file", "output_file"]
SPLITS = ("train", "validation", "test")
REPO = Path(__file__).resolve().parents[3]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_split(relative):
    """Retain the upstream spelling (valid on main, validation in some exports)."""
    names = {p for p in relative.parts[:-1] if p in {"train", "valid", "validation", "test"}}
    match = re.match(r"^(train|valid|validation|test)(?:[-_.]|$)", relative.stem)
    if match:
        names.add(match[1])
    if len(names) != 1:
        raise ValueError(f"{relative}: cannot identify a unique source split from the path")
    return names.pop()


def research_splits(ids, seed):
    if len(ids) < 3:
        raise ValueError(f"Three nonempty research splits require at least three eligible problem IDs (got {len(ids)})")
    ordered = sorted(ids, key=lambda tid: hashlib.sha256(f"{seed}/{tid}".encode()).digest())
    # Nearest 15% for each held-out split, reserving at least one problem for each arm.
    held = max(1, (15 * len(ordered) + 50) // 100)
    return dict(zip(ordered, ["train"] * (len(ordered) - 2 * held) + ["validation"] * held + ["test"] * held))


def aligned(group, left, right):
    if not isinstance(group, dict) or not all(isinstance(group.get(k), list) for k in (left, right)):
        raise ValueError(f"expected a struct of lists {left!r}, {right!r}")
    if len(group[left]) != len(group[right]):
        raise ValueError(f"unaligned {left!r} and {right!r} arrays")
    return zip(group[left], group[right])


def tests_from(group, source):
    tests = []
    for index, (stdin, stdout) in enumerate(aligned(group, "input", "output")):
        if not isinstance(stdin, str) or not isinstance(stdout, str):
            raise ValueError(f"{source}[{index}] has missing input/output text")
        tests.append(dict(stdin=stdin, stdout=stdout, index=index, source=source))
    return tests


def make_task(tid, row, location):
    if row["input_file"] != "" or row["output_file"] != "":
        raise ValueError("file-based or unspecified I/O")
    if not isinstance(row["description"], str) or not row["description"].strip():
        raise ValueError("missing problem statement")
    duration, memory = row["time_limit"], row["memory_limit_bytes"]
    if not isinstance(duration, dict):
        raise ValueError("missing contest time limit")
    seconds, nanos = duration.get("seconds"), duration.get("nanos")
    if (type(seconds) is not int or seconds < 0 or type(nanos) is not int
            or not 0 <= nanos < 10**9 or seconds == nanos == 0):
        raise ValueError("invalid contest time limit")
    if type(memory) is not int or memory <= 0:
        raise ValueError("missing or invalid contest memory limit")
    public = tests_from(row["public_tests"], "public")
    extra = tests_from(row["private_tests"], "private") + tests_from(row["generated_tests"], "generated")
    if not public or not extra:
        raise ValueError("missing public or additional tests")
    solutions = []
    for index, (language, code) in enumerate(aligned(row["incorrect_solutions"], "language", "solution")):
        if language == 3:
            if not isinstance(code, str) or not code.strip():
                raise ValueError(f"incorrect_solutions[{index}] has missing Python 3 source")
            solutions.append(dict(index=index, code=code))
    if not solutions:
        raise ValueError("no Python 3 entries in incorrect_solutions")
    provenance = {**location, "dataset": DATASET, "upstream_name": row["name"],
                  "incorrect_solutions_language": 3, "time_limit": duration,
                  "problem_url": f"https://codeforces.com/problemset/problem/{row['cf_contest_id']}/{row['cf_index']}"}
    return dict(problem_id=tid, statement=row["description"], cpu_seconds=seconds + nanos / 10**9,
                memory_bytes=memory, public_tests=public, additional_tests=extra,
                solutions=solutions, provenance=provenance)


def selected_rows(file, ids):
    """Read identity columns first. Only decode heavy rows from matching row groups."""
    missing = set(IDENTITY + PAYLOAD) - set(file.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing CodeContests columns: {sorted(missing)}")
    base = 0
    for group in range(file.num_row_groups):
        identities = file.read_row_group(group, columns=IDENTITY).to_pylist()
        wanted = {}
        for offset, row in enumerate(identities):
            tid = f"{row['cf_contest_id']}{row['cf_index']}"
            if row["source"] == 2 and tid in ids:
                wanted[offset] = tid
        if wanted:
            for offset, batch in enumerate(file.iter_batches(batch_size=1, row_groups=[group], columns=PAYLOAD)):
                if offset in wanted:
                    yield base + offset, wanted[offset], {**identities[offset], **batch.to_pylist()[0]}
                if offset >= max(wanted):
                    break
        base += len(identities)


def build(source, out, seed):
    import pyarrow.parquet as pq

    source, out = source.resolve(), out.resolve()
    if out.is_relative_to(REPO):
        raise ValueError("Choose an output directory outside the source repository")
    if out.exists():
        raise FileExistsError(f"Choose a new inventory directory: {out}")
    paths = sorted(source.rglob("*.parquet"))
    if not paths:
        raise ValueError(f"No parquet shards under {source}")
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = supported_ids()
    files, seen, excluded = [], set(), {}
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".inventory-") as temp:
        stage = Path(temp)
        for path in paths:
            relative = path.relative_to(source)
            split = source_split(relative)
            file = pq.ParquetFile(path)
            shard = {"shard": relative.as_posix(), "sha256": sha256(path), "source_split": split}
            files.append({**shard, "rows": file.metadata.num_rows})
            try:
                for index, tid, row in selected_rows(file, ids):
                    if tid in seen:
                        raise ValueError(f"Duplicate supported Codeforces problem {tid} across supplied rows")
                    seen.add(tid)
                    location = {**shard, "row": index}
                    try:
                        task = make_task(tid, row, location)
                    except ValueError as exc:
                        excluded[tid] = {**location, "reason": str(exc)}
                        continue
                    (stage / f"{tid}.json").write_text(json.dumps(task, ensure_ascii=False), encoding="utf-8")
            finally:
                file.close()
        splits = research_splits(seen - excluded.keys(), seed)
        publish = stage / "output"
        publish.mkdir()
        with (publish / "tasks.jsonl").open("w", encoding="utf-8") as tasks:
            for tid, split in sorted(splits.items()):
                row = json.loads((stage / f"{tid}.json").read_bytes())
                row["split"] = split
                tasks.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = {
            "dataset": DATASET, "dataset_url": "https://huggingface.co/datasets/deepmind/code_contests",
            "source_shards": files, "supported_problem_ids": sorted(ids),
            "missing_problem_ids": sorted(ids - seen), "excluded": excluded,
            "research_split_policy": "Order eligible problem IDs by SHA256(seed/problem_id). Reserve the final two 15% groups for validation and test, at least one ID each.",
            "seed": seed, "research_split_by_problem": splits,
            "research_split_counts": {k: list(splits.values()).count(k) for k in SPLITS},
            "inventory_sha256": sha256(publish / "tasks.jsonl"),
        }
        (publish / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        publish.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="directory containing official CodeContests parquet shards")
    parser.add_argument("--out", type=Path, required=True, help="new directory outside Git")
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    try:
        manifest = build(args.source_dir, args.out, args.seed)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(manifest["research_split_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
