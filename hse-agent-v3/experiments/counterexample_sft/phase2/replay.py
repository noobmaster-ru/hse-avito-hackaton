"""Create paired V2 prompts, local manifests and optional budgeted Next requests."""

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from decimal import Decimal
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import openrouter_eval as api  # noqa: E402

DATASETS = ("atcoder", "codeforces")
SEP = "\n\nProposed Python solution:\n"
SYSTEM = (
    "Find a new valid input that makes the proposed Python program terminate normally "
    "and print a wrong answer. Consider boundary cases and the specific code. "
    "Do not copy a sample. Return only the exact stdin, with all required lines. "
    "No explanation, output, labels or Markdown."
)
CF = " Use exactly one test case. The first line must be 1 (the number of cases t)."


def revise(messages, platform):
    system, user = messages
    statement, sep, code = user["content"].partition(SEP)
    marker = "\nEXAMPLES:" if platform == "atcoder" else "\nExamples:"
    body, found, _ = statement.partition(marker)
    if not (sep and found and code.strip() and body.strip() and platform in DATASETS):
        raise ValueError("Unexpected frozen prompt layout")
    return [
        dict(system, content=SYSTEM + (CF if platform == "codeforces" else "")),
        dict(user, content=body.rstrip() + SEP + code),
    ]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def encoded(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def prepare(root):
    jobs, metas = api.plan(root)
    texts = {}
    for ds in DATASETS:
        prompts = rows(root / ds / "test_prompts.jsonl")
        texts[ds] = [dict(p, messages=revise(p["messages"], ds)) for p in prompts]
        by_id = {p["pair_id"]: p["messages"] for p in texts[ds]}
        protocol = metas[ds]["protocol"]
        protocol.update(pairs_sha256=sha256(encoded(texts[ds])).hexdigest(), prompt_version="v2")
        metas[ds]["protocol_sha256"] = api.fingerprint(protocol)
        for group, slot, payload in jobs:
            if group == ds:
                payload["messages"] = by_id[slot["pair_id"]]
                slot["protocol_sha256"] = metas[ds]["protocol_sha256"]
    return jobs, metas, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--take", type=int)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    args.max_usd = Decimal("0.25")
    jobs, metas, texts = prepare(args.verified)
    print("V2", {d: m["protocol"]["pairs_sha256"] for d, m in metas.items()})
    print(len(jobs), "slots, initial reservation USD", sum(api.reserve(p) for _, _, p in jobs), flush=True)
    if not args.run:
        return
    os.umask(0o077)
    if args.out.resolve().is_relative_to(HERE.parents[3]):
        raise ValueError("Use a private working directory outside the checkout")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for ds, prompts in texts.items():
            (args.out / ds).mkdir(exist_ok=True)
            (args.out / ds / "test_prompts.jsonl").write_bytes(encoded(prompts))
        api.collect(jobs, metas, args)


if __name__ == "__main__":
    main()
