"""Collect paired, feedback-free Qwen3-Coder-Next samples via OpenRouter.

No network request without --run. The source must be a verified frozen cohort.
Only the two original messages are sent. Participant programs are never executed here.
"""

import argparse
import concurrent.futures
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request

import benchmark_score as bs
import hosted_judge as hj
import judge
from model_io import attempt_seed, CONFIG, fingerprint, read_rows

MODEL = "qwen/qwen3-coder-next"
ARM = "coder_next"
URL = "https://openrouter.ai/api/v1/chat/completions"
ROUTE = {
    "only": ["parasail"],
    "allow_fallbacks": False,
    "quantizations": ["bf16"],
    "require_parameters": True,
    "data_collection": "deny",
    "max_price": {"prompt": 0.12, "completion": 0.80, "request": 0},
}
GEN = CONFIG["generation"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def credential(path):
    if path:
        for line in path.read_text().splitlines():
            match = re.fullmatch(
                r"""\s*(?:export\s+)?OPENROUTER_API_KEY\s*=\s*['"]?(sk-or-[a-zA-Z0-9_-]+)['"]?\s*(?:#.*)?""",
                line,
            )
            if match:
                return match[1]
        raise ValueError("Missing or malformed OPENROUTER_API_KEY")
    return os.environ["OPENROUTER_API_KEY"]


def plan(root):
    registry = hj.read(hj.STUDY / "frozen.json")["evaluation_files"]
    jobs, metadata = [], {}
    for ds in ("atcoder", "codeforces"):
        prompts = root / ds / "test_prompts.jsonl"
        pairs = root / ds / "test_pairs.jsonl"
        for path in (prompts, pairs):
            bs.require(judge.file_digest(path) == registry[ds + "/" + path.name], "Wrong frozen input")
        bs.read_pairs(pairs, prompts)
        protocol = {
            "base": MODEL,
            "seed": CONFIG["seed"],
            "pairs_sha256": judge.file_digest(prompts),
            "generation": GEN,
            "provider": ROUTE,
            "sampler": "OpenRouter chat/completions",
        }
        sha = fingerprint(protocol)
        metadata[ds] = {"protocol": protocol, "protocol_sha256": sha, "model": ARM, "adapter_sha256": None}
        for prompt in read_rows(prompts):
            for i in range(1, GEN["attempts"] + 1):
                key = prompt["pair_id"]
                payload = {
                    "model": MODEL,
                    "messages": prompt["messages"],
                    "provider": ROUTE,
                    "seed": attempt_seed(key, i),
                    "temperature": GEN["temperature"],
                    "top_p": GEN["top_p"],
                    "max_tokens": GEN["max_tokens"],
                    "stream": False,
                }
                slot = {
                    "pair_id": key,
                    "attempt": i,
                    "seed": payload["seed"],
                    "model": ARM,
                    "protocol_sha256": sha,
                }
                jobs.append((ds, slot, payload))
    bs.require(len(jobs) == 375, "Unexpected number of requests")
    return jobs, metadata


def reserve(payload):
    # A byte per input token plus chat-template headroom and the full completion.
    n = sum(len(m["content"].encode()) for m in payload["messages"]) + 256
    rates = payload["provider"]["max_price"]
    return (
        n * Decimal(str(rates["prompt"])) + payload["max_tokens"] * Decimal(str(rates["completion"]))
    ) / 10**6


def parse_response(obj, payload):
    bs.require(
        obj.get("model") == MODEL and obj.get("provider", "").lower() == "parasail",
        "Unexpected model or route",
    )
    choices = obj["choices"]
    bs.require(len(choices) == 1 and choices[0]["finish_reason"] in {"stop", "length"}, "Invalid completion")
    msg = choices[0]["message"]
    bs.require(
        isinstance(msg.get("content"), str) and not msg.get("tool_calls"),
        "Assistant did not return plain text",
    )
    usage = obj["usage"]
    cost = Decimal(str(usage["cost"]))
    bs.require(0 <= cost <= reserve(payload), "Billing outside reserved bounds")
    bs.require(0 <= usage["completion_tokens"] <= payload["max_tokens"], "Unexpected token count")
    return {
        "stdin": msg["content"],
        "tokens": usage["completion_tokens"],
        "eos": choices[0]["finish_reason"] == "stop",
        "billing": {
            "cost_usd": str(cost),
            "input": usage["prompt_tokens"],
            "output": usage["completion_tokens"],
            "provider": obj["provider"],
            "model": obj["model"],
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
        },
    }


def request(payload, key):
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=100) as response:
        return parse_response(json.load(response), payload)


class Budget:
    """Reserve before sending. Even failed or interrupted sends count towards the cap."""

    def __init__(self, path, limit):
        self.path, self.limit, self.lock = path, limit, threading.Lock()
        self.spent = (
            sum((Decimal(row["reserved_usd"]) for row in judge.records(path)), Decimal(0))
            if path.exists()
            else Decimal(0)
        )

    def charge(self, slot, payload):
        amount = reserve(payload)
        with self.lock:
            bs.require(self.spent + amount <= self.limit, "Budget exhausted before next request")
            with self.path.open("a") as out:
                judge.write_line(out, {"slot": fingerprint(slot), "reserved_usd": str(amount)})
                out.flush()
                os.fsync(out.fileno())
            self.spent += amount


def collect(jobs, metadata, args):
    root = args.out
    cache = root / "responses"
    cache.mkdir(exist_ok=True)
    budget = Budget(root / "requests.jsonl", args.max_usd)
    key = credential(args.env_file)
    todo, done = [], []
    for ds, slot, payload in jobs:
        path = cache / (fingerprint(slot) + ".json")
        if path.exists():
            row = hj.read(path)
            bs.require(all(row[k] == v for k, v in slot.items()), "Inconsistent resume record")
            done.append(row)
        else:
            todo.append((ds, slot, payload, path))

    def fetch(item):
        ds, slot, payload, path = item
        for retry in range(3):
            budget.charge(slot, payload)
            try:
                result = request(payload, key)
            except urllib.error.HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or retry == 2:
                    raise RuntimeError(f"OpenRouter HTTP {exc.code}") from None
                time.sleep(3 * (retry + 1))
            else:
                row = {**slot, **result}
                judge.save_json(path, row)
                return row

    count = len(todo) if args.take is None else min(len(todo), args.take)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0, count, args.workers):
            done.extend(pool.map(fetch, todo[i : min(i + args.workers, count)]))
            if i == 0 or len(done) // 25 != (len(done) - args.workers) // 25 or i + args.workers >= count:
                print(
                    "Saved",
                    len(done),
                    "of",
                    len(jobs),
                    "cost USD",
                    sum(Decimal(r["billing"]["cost_usd"]) for r in done),
                    flush=True,
                )
    if len(done) != len(jobs):
        return
    totals = {}
    for ds, meta in metadata.items():
        dest = root / "samples" / ds
        dest.mkdir(exist_ok=True, parents=True)
        rows = [hj.read(cache / (fingerprint(slot) + ".json")) for d, slot, _ in jobs if d == ds]
        bills = [row.pop("billing") for row in rows]
        bs.write_rows(dest / (ARM + ".jsonl"), rows)
        judge.save_json(dest / (ARM + ".jsonl.meta.json"), meta)
        totals[ds] = {
            "responses": len(bills),
            "cost_usd": str(sum(Decimal(b["cost_usd"]) for b in bills)),
            "truncated": sum(not r["eos"] for r in rows),
            **{k: sum(b[k] for b in bills) for k in ("input", "output", "cached")},
        }
    judge.save_json(
        root / "usage.json",
        {
            "model": MODEL,
            "provider": ROUTE,
            "generation": GEN,
            "by_platform": totals,
            "physical_requests": sum(1 for _ in judge.records(budget.path)),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-usd", type=Decimal, default=Decimal("0.25"))
    parser.add_argument("--take", type=int)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    jobs, metadata = plan(args.verified)
    print(
        "Planned",
        len(jobs),
        "requests. Initial reservation USD",
        sum(reserve(p) for _, _, p in jobs),
        flush=True,
    )
    if not args.run:
        return
    bs.require(0 < args.max_usd <= Decimal("0.25"), "Limit must be in (0,0.25] USD")
    bs.require(not args.out.resolve().is_relative_to(hj.HERE.parents[2]), "Keep raw data outside Git")
    os.umask(0o077)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(jobs, metadata, args)


if __name__ == "__main__":
    main()
