"""Measure generated stdin validity for the frozen AtCoder and Codeforces cohorts."""
import argparse
import json
from pathlib import Path

import atcoder_oracles
import benchmark_score as benchmark
import external_eval
import judge
import report
import validators


def measure(frozen, samples, platform, *, include_extra=False):
    pairs_path = frozen / "test_pairs.jsonl"
    prompts_path = frozen / "test_prompts.jsonl"
    pairs = benchmark.read_pairs(pairs_path, prompts_path)
    if platform == "atcoder":
        catalogue = atcoder_oracles
        if include_extra:
            import atcoder_extra as catalogue
        registry = {"atcoder/" + slug: slug for slug in catalogue.ORACLES}
        evaluate = catalogue.evaluate
        prefix = "atcoder/"
    elif platform == "codeforces":
        registry = {pid: pid for pid in external_eval.SUPPORTED_IDS}
        evaluate = external_eval.expected_output
        prefix = "CF-"
    else:
        raise ValueError(f"Unknown platform: {platform}")

    problem_ids = {pair["problem_id"] for pair in pairs.values()}
    benchmark.require(all(pid.startswith(prefix) for pid in problem_ids), f"Unexpected cohort for {platform}")
    covered = {key: pair["problem_id"] for key, pair in pairs.items() if pair["problem_id"] in registry}
    coverage = {
        "pairs": report.ratio(len(covered), len(pairs)),
        "problems": report.ratio(len(set(covered.values())), len(problem_ids)),
        "covered_problem_ids": sorted(set(covered.values())),
        "uncovered_problem_ids": sorted(problem_ids - registry.keys()),
    }
    source = {"test_pairs_sha256": judge.file_digest(pairs_path), "test_prompts_sha256": judge.file_digest(prompts_path)}
    arms, metadata, per_pair = {}, {}, {}
    models = ["base", "adapter"]
    if platform == "codeforces" and (samples / "adapter_statement_only.jsonl").exists():
        models.append("adapter_statement_only")
    for model in models:
        path = samples / (model + ".jsonl")
        meta, rows = benchmark.read_arm(path, model, pairs, source["test_prompts_sha256"])
        metadata[model] = meta
        source[model + "_candidates_sha256"] = judge.file_digest(path)
        first = any_valid = candidates = 0
        for key, pid in covered.items():
            valid_attempts = []
            for attempt in report.ATTEMPTS:
                try:
                    evaluate(registry[pid], rows[key, attempt]["stdin"])
                except validators.InvalidInput:
                    continue
                valid_attempts.append(attempt)
            per_pair.setdefault(key, {"problem_id": pid})[model + "_valid_attempts"] = sorted(valid_attempts)
            first += 1 in valid_attempts
            any_valid += bool(valid_attempts)
            candidates += len(valid_attempts)
        if covered:
            arms[model] = {
                "valid_candidates": report.ratio(candidates, len(covered) * len(report.ATTEMPTS)),
                "valid_input_at_1": report.ratio(first, len(covered)),
                "valid_input_at_5": report.ratio(any_valid, len(covered)),
            }
    benchmark.check_comparison(metadata)
    return {"status": "complete" if covered else "no_covered_pairs", "coverage": coverage, "arms": arms,
            "per_pair": per_pair, "sources": source, "generation": metadata}


def assess(run_dir, *, include_extra=False):
    results = {name: measure(run_dir / name, run_dir / "samples" / name, name, include_extra=include_extra)
               for name in ("atcoder", "codeforces")}
    adapter_ids = {row["generation"]["adapter"]["adapter_sha256"] for row in results.values()}
    benchmark.require(len(adapter_ids) == 1, "The cohorts use different adapter weights")
    tools = (Path(__file__), Path(benchmark.__file__), Path(atcoder_oracles.__file__),
             Path(external_eval.__file__), Path(validators.__file__))
    if include_extra:
        import atcoder_extra
        tools += (Path(atcoder_extra.__file__),)
    summary = {"measurement": "generated_input_validity", "cohorts": results,
               "sources_sha256": {p.name: judge.file_digest(p) for p in tools}}
    if include_extra:
        summary["scope"] = "post_hoc_extended_atcoder"
    filename = "input-validity-extended.json" if include_extra else "input-validity.json"
    judge.save_json(run_dir / filename, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Colab run directory with frozen data and samples")
    parser.add_argument("--include-extra", action="store_true", help="Also check nine post hoc AtCoder tasks")
    args = parser.parse_args()
    for name, result in assess(args.run_dir, include_extra=args.include_extra)["cohorts"].items():
        print(name, json.dumps({k: result[k] for k in ("status", "coverage", "arms")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
