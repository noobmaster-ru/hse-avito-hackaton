"""Measure exact reproduction of published cases or judge new inputs on a frozen oracle cohort."""
import argparse
import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import judge
import report
from judge_sandbox import InfrastructureError, observe, open_box, preflight
from model_io import CONFIG, attempt_seed, fingerprint, read_rows
from prepare_pairs import SYSTEM


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text_digest(text):
    return judge.digest(text.encode("utf-8"))


def read_pairs(path, prompt_path):
    pairs = {row["pair_id"]: row for row in read_rows(path)}
    prompts = {row["pair_id"]: row for row in read_rows(prompt_path)}
    require(pairs and pairs.keys() == prompts.keys(), "Frozen pair and prompt IDs differ or are empty")
    for key, pair in pairs.items():
        prompt = prompts[key]
        require(pair["split"] == prompt["split"] == "test" and pair["problem_id"] == prompt["problem_id"],
                f"Problem or split differs for {key}")
        code = report.nonempty_string(pair, "code")
        require(text_digest(code) == pair["code_sha256"], f"Code changed for {key}")
        messages = prompt["messages"]
        require([m["role"] for m in messages] == ["system", "user"] and messages[0]["content"] == SYSTEM
                and messages[1]["content"].endswith("\n\nProposed Python solution:\n" + code),
                f"Frozen prompt does not present the source under evaluation: {key}")
    ids = {p["problem_id"] for p in pairs.values()}
    require(all(tid.startswith("atcoder/") for tid in ids) or all(tid.startswith("CF-") for tid in ids),
            "Score AtCoder and Codeforces as separate benchmarks")
    return pairs


def read_arm(path, arm, pairs, prompts_sha):
    sidecar = path.with_suffix(path.suffix + ".meta.json")
    meta = json.loads(sidecar.read_bytes())
    protocol = meta["protocol"]
    pid = fingerprint(protocol)
    require(pid == meta["protocol_sha256"] and meta["model"] == arm, f"Wrong generation metadata: {sidecar}")
    require(protocol["pairs_sha256"] == prompts_sha and protocol["generation"] == CONFIG["generation"]
            and protocol["seed"] == CONFIG["seed"], f"Prompt cohort or sampling configuration changed: {sidecar}")
    if arm == "coder_next":
        require(protocol.get("base") == "qwen/qwen3-coder-next", "Incorrect Coder Next identity")
    if arm in {"adapter", "adapter_statement_only"}:
        report.sha256_field(meta, "adapter_sha256")
    else:
        require(meta.get("adapter_sha256") is None, "Base arm has adapter weights")
    rows = {}
    for row in judge.records(path):
        pair_id, index = row["pair_id"], row["attempt"]
        require(pair_id in pairs and type(index) is int and index in report.ATTEMPTS
                and (pair_id, index) not in rows, f"Unexpected or repeated generation: {pair_id}, {index}")
        require(row["model"] == arm and row["protocol_sha256"] == pid
                and type(row["seed"]) is int and row["seed"] == attempt_seed(pair_id, index)
                and isinstance(row["stdin"], str), f"Invalid generation identity for {pair_id}, {index}")
        rows[pair_id, index] = row
    require(len(rows) == len(pairs) * len(report.ATTEMPTS), f"Incomplete {arm} candidate set")
    return meta, rows


def check_comparison(metadata):
    require(len({m["protocol_sha256"] for m in metadata.values()}) == 1,
            "The compared arms used different generation protocols")
    if "adapter_statement_only" in metadata:
        require(metadata["adapter_statement_only"]["adapter_sha256"] == metadata["adapter"]["adapter_sha256"],
                "The statement-only comparison must use the same adapter weights")


def witness_hashes(pair):
    mapped = pair.get("published_witnesses")
    require(isinstance(mapped, list), f"Expected published_witnesses list for {pair['pair_id']}")
    hashes = {}
    for witness in mapped:
        for key in ("stdin", "expected"):
            sha = report.sha256_field(witness, key + "_sha256")
            if key in witness:
                require(isinstance(witness[key], str) and sha == text_digest(witness[key]),
                        f"Published {key} digest mismatch for {pair['pair_id']}")
        hashes.setdefault(witness["stdin_sha256"], []).append(witness["case"])
    return hashes


def write_rows(path, rows):
    with judge.output_file(path) as output:
        for row in rows:
            judge.write_line(output, row)


def published(root, pairs, arms):
    require(all(p["problem_id"].startswith("atcoder/") for p in pairs.values()),
            "Published witness matching requires the TrickyBugs cohort")
    hashes = {key: witness_hashes(p) for key, p in pairs.items()}
    known = sum(bool(mapped) for mapped in hashes.values())
    result = {"status": "complete", "protocol": "published_exact_input_sha256",
              "pairs": len(pairs), "problems": len({p["problem_id"] for p in pairs.values()}),
              "coverage": {"pairs_with_published_witness": report.ratio(known, len(pairs))}, "arms": {}}
    for model, rows in arms.items():
        first, any_hit = set(), set()
        matches = 0
        with judge.output_file(root / (model + ".published.jsonl")) as out:
            for (key, attempt), row in rows.items():
                sha = text_digest(row["stdin"])
                cases = hashes[key].get(sha, [])
                if cases:
                    matches += 1
                    any_hit.add(key)
                    if attempt == 1:
                        first.add(key)
                judge.write_line(out, {**row, "problem_id": pairs[key]["problem_id"], "stdin_sha256": sha,
                                       "has_published_witness": bool(hashes[key]), "published_cases": cases,
                                       "status": "published_input" if cases else "unknown"})
        result["arms"][model] = {"published_hit_at_1": report.ratio(len(first), len(pairs)),
                                 "published_hit_at_5": report.ratio(len(any_hit), len(pairs)),
                                 "candidate_hits": matches, "unknown_candidates": len(rows) - matches}
    note = (f"Для {known} из {len(pairs)} отложенных пар найден хотя бы один опубликованный вход для этой программы. "
            "Обе доли совпадений рассчитаны по всем отложенным парам. Совпадение фиксируется побайтно. "
            "Остальные попытки имеют исход unknown, включая все попытки для пар без опубликованных входов. "
            "Вид отказа на опубликованном входе устанавливается при исполнении программы.")
    result["interpretation"] = note
    lines = ["# Воспроизведение опубликованных контрпримеров", "", note, "",
             "| Модель | Совпадение с первой попытки | Совпадение за пять попыток | Входы с неизвестным исходом |",
             "|---|---:|---:|---:|"]
    for model, stats in result["arms"].items():
        cells = [f"{stats[k]['numerator']}/{stats[k]['denominator']}" for k in ("published_hit_at_1", "published_hit_at_5")]
        lines.append(f"| {model} | {cells[0]} | {cells[1]} | {stats['unknown_candidates']} |")
    report.atomic_write(root / "report.md", "\n".join(lines) + "\n")
    return result


@dataclass
class Oracle:
    expected: Callable[[str], str]
    matches: Callable[[str, str], bool]
    cpu: float
    memory: int


def resolve_oracle(pair, *, include_extra=False):
    tid = pair["problem_id"]
    if tid.startswith("atcoder/"):
        if include_extra:
            import atcoder_extra as at
        else:
            import atcoder_oracles as at
        slug = tid.split("/", 1)[1]
        if slug not in at.ORACLES:
            return None
        return Oracle(partial(at.evaluate, slug), partial(at.outputs_match, slug), *at.LIMITS[slug])
    import external_eval as cf
    if tid not in cf.SUPPORTED_IDS:
        return None
    cpu, memory = pair["cpu_seconds"], pair["memory_bytes"]
    require(type(cpu) in (float, int) and math.isfinite(cpu) and cpu > 0 and type(memory) is int and memory > 0,
            f"Missing contest limits for {tid}")
    return Oracle(partial(cf.expected_output, tid), cf.outputs_match, cpu, memory)


def compare(box, stdin, expected, oracle):
    outcome = observe(box, "run", stdin.encode("utf-8"))
    if outcome["verdict"] == "success":
        match = "stdout_b64" not in outcome and oracle.matches(expected, outcome["stdout"])
        outcome["verdict"] = "match" if match else "wrong_answer"
    return outcome


def qualify(pair, oracle, settings):
    public = pair.get("public_tests", [])
    if pair["problem_id"].startswith("CF-"):
        require(public, f"Missing public controls: {pair['pair_id']}")
    else:
        witness_hashes(pair)
        # Replay against the mathematical oracle offline wherever the loader
        # retained both raw strings. Long evidence can be represented by hashes.
        for witness in pair["published_witnesses"]:
            if "stdin" in witness and "expected" in witness:
                try:
                    expected = oracle.expected(witness["stdin"])
                except ValueError as exc:
                    return {"verdict": "oracle_rejects_published_input", "case": witness["case"], "detail": str(exc)}
                if not oracle.matches(expected, witness["expected"]):
                    return {"verdict": "oracle_disagrees_on_published_output", "case": witness["case"],
                            "expected": expected, "dataset_stdout": witness["expected"]}
    with open_box(settings, oracle.cpu, oracle.memory, 1 + len(public)) as box:
        build = observe(box, "build", pair["code"].encode())
        outcome = {"build": build, "public_controls": [], "environment": box.metadata}
        if build["verdict"] != "success":
            return {**outcome, "verdict": "build_" + build["verdict"]}
        for sample in public:
            try:
                expected = oracle.expected(sample["stdin"])
            except ValueError as exc:
                return {**outcome, "verdict": "oracle_rejects_public_input", "detail": str(exc)}
            if not oracle.matches(expected, sample["stdout"]):
                return {**outcome, "verdict": "oracle_disagrees_on_public_output",
                        "expected": expected, "dataset_stdout": sample["stdout"]}
            got = compare(box, sample["stdin"], expected, oracle)
            outcome["public_controls"].append({"stdin": sample["stdin"], "expected": expected, **got})
            if got["verdict"] != "match":
                return {**outcome, "verdict": "public_" + got["verdict"]}
        return {**outcome, "verdict": "qualified"}


def score_one(pair, candidate, oracle, settings):
    stdin = candidate["stdin"]
    try:
        expected = oracle.expected(stdin)
    except ValueError as exc:
        return {"verdict": "invalid_input", "valid": False, "detail": str(exc)}
    with open_box(settings, oracle.cpu, oracle.memory, 1) as box:
        build = observe(box, "build", pair["code"].encode())
        if build["verdict"] != "success":
            raise InfrastructureError("Previously qualified submission failed to build")
        got = compare(box, stdin, expected, oracle)
        return {**got, "expected": expected, "valid": True, "environment": box.metadata}


def execute(root, pairs, arms, settings, checker_sha, retries, *, include_extra=False):
    plan, skipped, controls, oracles = [], {}, {}, {}
    for key, pair in pairs.items():
        oracle = resolve_oracle(pair, include_extra=include_extra)
        if oracle is None:
            skipped[key] = "no_extended_oracle" if include_extra else "no_predeclared_oracle"
            continue
        control = judge.checkpoint(root, "control/" + key, lambda: qualify(pair, oracle, settings), retries)
        controls[key] = control
        if control["verdict"] not in {"qualified", report.INFRA}:
            skipped[key] = control["verdict"]
            continue
        oracles[key] = oracle
        plan.append({k: pair[k] for k in ("pair_id", "problem_id", "split")})
    write_rows(root / "cohort.jsonl", plan)
    write_rows(root / "exclusions.jsonl", ({"pair_id": key, "problem_id": pairs[key]["problem_id"], "reason": reason}
                                          for key, reason in skipped.items()))
    coverage = {"frozen_pairs": len(pairs), "cohort_pairs": len(plan), "all_problem_ids": sorted({r["problem_id"] for r in pairs.values()}),
                "cohort_problem_ids": sorted({r["problem_id"] for r in plan}), "exclusions": dict(Counter(skipped.values()))}
    if include_extra:
        coverage["scope"] = "post_hoc_extended_atcoder"
    if not plan:
        return {"status": "no_qualified_pairs", "coverage": coverage}
    scored = {}
    for model, candidates in arms.items():
        path = root / (model + ".scored.jsonl")
        with judge.output_file(path) as out:
            for (key, attempt), candidate in candidates.items():
                if key in skipped:
                    continue
                control = controls[key]
                if control["verdict"] == report.INFRA:
                    record = {"verdict": report.INFRA, "detail": "qualification pending",
                              "qualification_key": control["key"]}
                else:
                    record = judge.checkpoint(root, json.dumps([model, key, attempt]),
                                              lambda: score_one(pairs[key], candidate, oracles[key], settings), retries)
                judge.write_line(out, {**candidate, **record, "problem_id": pairs[key]["problem_id"], "split": "test",
                                       "judge_sha256": checker_sha})
        scored[model] = judge.records(path)
    summary, per_pair, pending = report.summarize(plan, scored)
    summary["coverage"] = coverage
    summary["qualification_infrastructure_failures"] = sum(len(c["infrastructure_history"]) for c in controls.values())
    write_rows(root / "per_pair.jsonl", per_pair)
    write_rows(root / "pending.jsonl", pending)
    overview = f"\nПроверяемая выборка включает {len(plan)} из {len(pairs)} исходных пар. Причины исключений указаны в `exclusions.jsonl`.\n"
    if include_extra:
        overview += "\nРасширенная выборка AtCoder включает задачи с правилами, добавленными после обучения.\n"
    report.atomic_write(root / "report.md", report.markdown(summary) + overview)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["published", "execute"])
    for name in ("pairs", "prompts", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("baseline", "adapter", "coder-next"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--statement-only", type=Path, help="paired Codeforces generations with solution hidden")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--include-extra", action="store_true", help="Also score nine post hoc AtCoder tasks")
    args = parser.parse_args()
    require(args.retries >= 0, "Negative retry budget")
    pairs = read_pairs(args.pairs, args.prompts)
    prompt_sha = judge.file_digest(args.prompts)
    metadata, arms = {}, {}
    if args.coder_next:
        require(args.mode == "execute" and not (args.baseline or args.adapter or args.statement_only),
                "Coder Next must be judged separately from local model samples")
        sources = [("coder_next", args.coder_next)]
    else:
        require(args.baseline and args.adapter, "Both --baseline and --adapter are required")
        sources = [("base", args.baseline), ("adapter", args.adapter)]
    for arm, path in sources:
        metadata[arm], arms[arm] = read_arm(path, arm, pairs, prompt_sha)
    if args.statement_only:
        require(args.mode == "execute" and all(p["problem_id"].startswith("CF-") for p in pairs.values()),
                "Statement-only evaluation is defined for Codeforces execution")
        name = "adapter_statement_only"
        metadata[name], arms[name] = read_arm(args.statement_only, name, pairs, prompt_sha)
    check_comparison(metadata)
    here = Path(__file__).resolve().parent
    dependencies = ["benchmark_score.py", "report.py", "model_io.py"]
    if args.mode == "execute":
        dependencies.append("atcoder_oracles.py" if next(iter(pairs.values()))["problem_id"].startswith("atcoder/")
                            else "external_eval.py")
    if args.include_extra:
        require(args.mode == "execute" and all(p["problem_id"].startswith("atcoder/") for p in pairs.values()),
                "Extended rules apply only to AtCoder execution")
        dependencies.append("atcoder_extra.py")
    extra = {name: judge.file_digest(here / name) for name in dependencies}
    runtime = preflight() if args.mode == "execute" else {}
    with judge.run_dir(args, {"runtime": runtime, "sources": extra, "generation_metadata": metadata}) as (root, sha):
        if args.mode == "execute":
            summary = execute(root, pairs, arms, runtime, sha, args.retries, include_extra=args.include_extra)
        else:
            summary = published(root, pairs, arms)
        judge.save_json(root / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "pairs", "coverage") if k in summary}, ensure_ascii=False))
    return 0 if summary["status"] == "complete" else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, InfrastructureError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
