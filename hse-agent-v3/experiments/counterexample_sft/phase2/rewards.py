"""Exhaustive judge for a finite input domain, independent of generated strings."""

import argparse
import concurrent.futures
import itertools
import json
from pathlib import Path
from mining import HERE, canonical, sha, run_one, sandbox, fingerprint

SIZES = {4: 8, 6: 4, 44: 210, 87: 60}
MAX_PROGRAMS = {4: 32, 6: 32, 44: 16, 87: 24}


def domain(index):
    if index == 4:
        return {"".join(s): str(700 + 100 * s.count("o")) for s in itertools.product("ox", repeat=3)}
    if index == 6:
        return dict(zip("ACGT", "TGCA"))
    if index == 44:
        return {f"{a} {b}": str(a + b if b % a == 0 else b - a) for a in range(1, 21) for b in range(a, 21)}
    if index == 87:
        return {str(n): str(0 if n % 2 else 2 ** (n // 2)) for n in range(1, 61)}
    raise ValueError(index)


def selection(tasks):
    return [t for t in tasks if t["index"] in SIZES]


def judge(t, settings):
    index = t["index"]
    table = domain(index)
    if len(table) != SIZES[index] or not all(table[x.strip()] == y.strip() for _, x, y in t["tests"]):
        raise ValueError("Domain check failed")
    # Probe the most informative cases first. Keep only complete tables with
    # both a normal correct answer and a confirmed WA.
    keys = list(table)
    prefix = [x.strip() for _, x, _ in t["tests"]]
    inputs = list(dict.fromkeys(prefix + keys))
    tests = [(j, k + "\n", table[k]) for j, k in enumerate(inputs)]
    chosen = []
    for j, src in reversed(t["bugs"]):
        first = run_one(settings, t, src, tests[:12])
        if {s[1] for s in first} != {"wa", "ok"} or len(first) != len(tests[:12]):
            continue
        rest = run_one(settings, t, src, tests[12:]) if len(tests) > 12 else []
        checks = first + rest
        if len(checks) != len(tests) or any(row[1] == "exception" for row in checks):
            continue
        chosen.append(dict(program=j, code_sha256=sha(src), checks=checks))
        if len(chosen) >= MAX_PROGRAMS[index]:
            break
    print(index, "programs with exhaustive mixed rewards", len(chosen), flush=True)
    return dict(index=index, task_sha256=fingerprint(t), keys=inputs, chosen=chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tasks = selection(json.loads(args.source.read_bytes()))
    if fingerprint(tasks) != (HERE / "domains.sha256").read_text().strip():
        raise ValueError("Source changed")
    settings = sandbox.preflight()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(lambda t: judge(t, settings), tasks))
    args.out.write_text(canonical(result))


if __name__ == "__main__":
    main()
