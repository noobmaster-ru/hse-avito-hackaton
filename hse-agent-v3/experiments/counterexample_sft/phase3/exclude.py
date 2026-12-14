"""Build a private exclusion index without executing any program."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import zipfile


SEP = "\n\nProposed Python solution:\n"


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def norm(text):
    text = text.removeprefix("Problem statement:\n")
    text = re.split(r"\n(?:Examples?|EXAMPLES|Sample Input(?: 1)?):?\s*\n", text)[0]
    return " ".join(text.casefold().split())


def task_id(x):
    return re.sub(r"^CF-", "", x).replace("_", "").casefold()


def build(old, archive):
    tasks, statements, solutions = set(), set(), set()

    def add(task, request):
        body, sep, code = request.partition(SEP)
        if not sep or not code.strip() or not norm(body):
            raise ValueError("Malformed training pair")
        tasks.add(task_id(task))
        statements.add(digest(norm(body)))
        solutions.add(digest(code.strip()))

    with zipfile.ZipFile(archive) as z:
        for folder, part in [
            ("atcoder", "train"),
            ("atcoder", "validation"),
            ("atcoder", "test_prompts"),
            ("codeforces", "test_prompts"),
        ]:
            for line in z.read(folder + "/" + part + ".jsonl").splitlines():
                row = json.loads(line)
                add(row.get("problem_id", row["pair_id"].split(":")[0]), row["messages"][1]["content"])

    for role in ["train", "dev", "grpo"]:
        for line in (old / "data" / (role + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            add(row["problem_id"], row["messages"][1]["content"])
    for platform in ["atcoder", "codeforces"]:
        for line in (old / "verified" / platform / "test_pairs.jsonl").read_text().splitlines():
            row = json.loads(line)
            tasks.add(task_id(row["problem_id"]))
            solutions.add(digest(row["code"].strip()))
    return dict(tasks=sorted(tasks), statements=sorted(statements), solutions=sorted(solutions))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = build(args.old, args.archive)
    args.output.write_text(json.dumps(data, sort_keys=True))
    print({k: len(v) for k, v in data.items()})
