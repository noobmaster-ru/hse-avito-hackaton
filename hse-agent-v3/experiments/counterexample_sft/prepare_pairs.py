"""Freeze problem-disjoint SFT examples and blind test prompts from a completed judge mine run."""
import argparse
import collections
import fcntl
import json
import os
import tempfile
from pathlib import Path

from judge import digest, input_hash, records, write_line
from model_io import CONFIG, fingerprint, prompt_tokens, sha256_file, training_tokens, verify_model
from validators import judge_input, outputs_equal, split_cases

SPLITS = ("test", "validation", "train")
SYSTEM = (
    "Given a programming contest problem and a proposed Python solution, produce one valid "
    "standard input on which the solution finishes and gives a wrong answer. Respond with "
    "the exact standard input only, without Markdown or explanation."
)


def load_json(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_run(root):
    config = load_json(root / "judge_config.json")
    summary = load_json(root / "summary.json")
    checkout = Path(__file__).resolve().parent
    checker = {"settings": config["settings"], "files": config["files"]}
    check(config["arguments"]["command"] == "mine", "Expected a judge mine run")
    check(digest(json.dumps(checker, sort_keys=True).encode()) == config["judge_sha256"],
          "Inconsistent mined judge configuration")
    for path in (checkout / "judge.py", checkout / "judge_sandbox.py", checkout / "validators.py",
                 checkout.parents[1] / "harness/runtime/sandbox.py"):
        check(sha256_file(path) == config["files"][path.name], f"Different judge revision: {path.name}")
    check(summary.get("infrastructure_unresolved") == 0, "Mining has unresolved infrastructure failures")

    tasks = {}
    counts = collections.Counter()
    for task in records(root / "selection.jsonl"):
        tid = task["problem_id"]
        check(tid not in tasks and task["split"] in SPLITS, f"Invalid problem or split assignment: {tid}")
        tasks[tid] = task
        if "counts" in task:
            counts["tasks_qualified"] += 1
            counts["infrastructure_unresolved"] += task["counts"].get("infrastructure_error", 0)
            n = task["counts"].get("verified", 0)
            counts["verified_" + task["split"]] += n
            counts["tasks_with_pairs_" + task["split"]] += bool(n)
        else:
            check(bool(task["reason"]), f"Unexplained mining exclusion: {tid}")
            counts["tasks_excluded"] += 1
    for key in ("tasks_qualified", "tasks_excluded", "infrastructure_unresolved",
                *("verified_" + s for s in SPLITS), *("tasks_with_pairs_" + s for s in SPLITS)):
        check(counts[key] == summary.get(key, 0), f"Mining selection and summary differ: {key}")
    pairs = list(records(root / "pairs.jsonl"))
    per_task = collections.Counter(pair["problem_id"] for pair in pairs)
    expected = collections.Counter({tid: task.get("counts", {}).get("verified", 0) for tid, task in tasks.items()})
    check(per_task == expected, "Mining pair counts differ from the final problem selection")
    check(len({p["pair_id"] for p in pairs}) == len(pairs), "Repeated mined pair ID")
    return config, tasks, pairs


def check_execution(record, verdict, container):
    metrics = record["metrics"]
    check(record["verdict"] == verdict and metrics["exit_code"] == 0 and not metrics.get("signal")
          and metrics.get("executed", True) and not metrics.get("stdout_truncated")
          and not metrics.get("stderr_truncated") and not metrics.get("capture_incomplete")
          and metrics["container_id"] == container, f"Missing completed {verdict} execution")


def check_pair(root, pair, task, config):
    pid, tid = pair["pair_id"], pair["problem_id"]
    code_hash = digest(pair["code"].encode())
    check(pid == tid + "-" + code_hash and pair["code_sha256"] == code_hash, f"Source mismatch: {pid}")
    check(pair["split"] == task["split"] and pair["judge_sha256"] == config["judge_sha256"],
          f"Wrong split or judge: {pid}")
    path = Path("observations") / (digest(pid.encode()) + ".json")
    check(pair["evidence"] == path.as_posix(), f"Wrong evidence path: {pid}")
    evidence = load_json(root / path)
    env = evidence["environment"]
    check(evidence["key"] == pid and evidence["verdict"] == "verified" and env["container_id"]
          and env["image_id"] == config["settings"]["image"], f"Wrong observation: {pid}")
    check_execution(evidence["build"], "success", env["container_id"])
    public = evidence["public"]
    check(len(public) == task["public_tests"] == pair["public_tests"] > 0, f"Incomplete public tests: {pid}")
    public_inputs = set()
    for index, result in enumerate(public):
        check_execution(result, "match", env["container_id"])
        expected = judge_input(tid, result["stdin"])
        check(result["source"] == "public" and result["index"] == index and result["expected"] == expected
              and "stdout_b64" not in result and outputs_equal(tid, result["stdout"], expected)
              and outputs_equal(tid, result["dataset_stdout"], expected), f"Inconsistent public test: {pid}")
        public_inputs.add(input_hash(result["stdin"]))
        public_inputs.update(input_hash(stdin) for stdin, _ in split_cases(tid, result["stdin"]))

    additional = evidence["additional"]
    check(0 < len(additional) <= task["additional_tests"] == pair["additional_tests"],
          f"Missing additional test: {pid}")
    result = additional[-1]
    check_execution(result, "wrong_answer", env["container_id"])
    expected = judge_input(tid, result["stdin"])
    check(all(pair[k] == result[k] for k in ("stdin", "expected", "stdout"))
          and pair["witness_source"] == result["source"] != "public"
          and pair["witness_index"] == result["index"]
          and pair["witness_case_index"] == result.get("case_index")
          and input_hash(result["stdin"]) not in public_inputs
          and expected == result["expected"] and outputs_equal(tid, result["dataset_stdout"], expected)
          and not outputs_equal(tid, result["stdout"], expected), f"Inconsistent wrong-answer witness: {pid}")
    return sha256_file(root / path)


def encode_pair(pair, tokenizer):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content":
                "Problem statement:\n" + pair["statement"] + "\n\nProposed Python solution:\n" + pair["code"]}]
    record = {key: pair[key] for key in ("problem_id", "pair_id", "split")}
    prompt_size = len(prompt_tokens(tokenizer, messages))
    context = CONFIG["context"]
    budget = CONFIG["generation"]["max_tokens"]
    if pair["split"] == "test":
        if prompt_size + budget > context:
            return None, "prompt_exceeds_generation_context"
    else:
        messages.append({"role": "assistant", "content": pair["stdin"]})
        ids, prefix = training_tokens(tokenizer, messages)
        if len(ids) > context:
            return None, "training_sequence_exceeds_context"
        # At the generation cap the final text token may be emitted without EOS.
        if len(ids) - prefix - 1 > budget:
            return None, "target_exceeds_generation_budget"
    return {**record, "messages": messages}, None


def prepare(root, tokenizer, base_manifest, out):
    out = out.resolve()
    check(not out.is_relative_to(Path(__file__).resolve().parents[3]), "Choose an output outside Git")
    check(not out.exists(), "Choose a fresh output directory")
    config, tasks, pairs = read_run(root)
    outputs = {name: [] for name in ("train", "validation", "test_prompts", "test_pairs", "exclusions")}
    evidence_hashes = {}
    source_splits = {}
    split_counts = collections.Counter()
    for pair in sorted(pairs, key=lambda p: (SPLITS.index(p["split"]), p["problem_id"], p["pair_id"])):
        pid, tid, split = (pair[k] for k in ("pair_id", "problem_id", "split"))
        evidence_hashes[pid] = check_pair(root, pair, tasks[tid], config)
        other_split = source_splits.get(pair["code_sha256"])
        try:
            row, reason = encode_pair(pair, tokenizer)
        except ValueError as err:
            row, reason = None, str(err)
        if other_split is not None and other_split != split:
            reason = "duplicate_source_in_" + other_split
        if reason:
            outputs["exclusions"].append({"pair_id": pid, "problem_id": tid, "split": split, "reason": reason})
            continue
        source_splits[pair["code_sha256"]] = split
        split_counts[split] += 1
        if split == "test":
            outputs["test_prompts"].append(row)
            # Just the scoring inputs. Known test labels stay in the mining archive.
            outputs["test_pairs"].append({k: pair[k] for k in
                ("pair_id", "problem_id", "split", "code", "cpu_seconds", "memory_bytes", "judge_sha256")})
        else:
            outputs[split].append(row)

    for split in SPLITS:
        if split_counts[split] == 0:
            reasons = collections.Counter(r["reason"] for r in outputs["exclusions"] if r["split"] == split)
            raise ValueError(f"No eligible pairs in {split}. Exclusions: {dict(reasons)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        hashes = {}
        for name, rows in outputs.items():
            dest = stage / (name + ".jsonl")
            with dest.open("x", encoding="utf-8") as file:
                for row in rows:
                    write_line(file, row)
            hashes[dest.name] = sha256_file(dest)
        manifest = {
            "base_sha256": fingerprint(base_manifest), "base": base_manifest["base"],
            "template_sha256": fingerprint(tokenizer.chat_template), "judge_sha256": config["judge_sha256"],
            "context": CONFIG["context"], "generation_max_tokens": CONFIG["generation"]["max_tokens"],
            "inputs_sha256": {p: sha256_file(root / p) for p in
                              ("pairs.jsonl", "selection.jsonl", "summary.json", "judge_config.json")},
            "evidence_sha256": evidence_hashes, "outputs_sha256": hashes,
            "preparation_sha256": sha256_file(Path(__file__)),
            "tokenization_sha256": sha256_file(Path(__file__).with_name("model_io.py")),
            "split_problem_ids": {split: sorted({p["problem_id"] for p in
                                  outputs["test_prompts" if split == "test" else split]}) for split in SPLITS},
            "included": dict(split_counts), "excluded": len(outputs["exclusions"]),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.rename(stage, out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mined-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path, help="Local verified MLX base")
    source.add_argument("--hf-tokenizer", action="store_true", help="Pinned upstream tokenizer for the CUDA backend")
    args = parser.parse_args()
    if args.hf_tokenizer:
        from transformers import AutoTokenizer

        base = {"base": {k: CONFIG["base"][k] for k in ("repo", "revision")}, "backend": "huggingface"}
        tokenizer = AutoTokenizer.from_pretrained(
            base["base"]["repo"], revision=base["base"]["revision"], trust_remote_code=False)
    else:
        from mlx_lm import load

        base = verify_model(args.model_dir)
        _, tokenizer = load(str(args.model_dir.resolve()), lazy=True)
    # A copied completed run may omit the advisory lock file.
    lock_path = args.mined_dir / ".lock"
    if lock_path.exists():
        with lock_path.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            result = prepare(args.mined_dir, tokenizer, base, args.out)
    else:
        result = prepare(args.mined_dir, tokenizer, base, args.out)
    print(json.dumps(result["included"], sort_keys=True))


if __name__ == "__main__":
    main()
