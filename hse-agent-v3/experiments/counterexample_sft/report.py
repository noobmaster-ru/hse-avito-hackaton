"""Summarize a fixed cohort and five judge-scored, feedback-free samples per pair."""
import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


ATTEMPTS = range(1, 6)
SUCCESS = "wrong_answer"
INFRA = "infrastructure_error"
TERMINAL = {
    SUCCESS, "match", "invalid_input", "runtime_error", "time_limit",
    "wall_timeout", "memory_limit", "local_limit", "abnormal_exit", "compilation_error",
}
METRICS = ("success_at_1", "success_at_5", "valid_candidates")
LABELS = ("Success@1", "Success@5", "Допустимые входы")
GROUPS = {
    "helped": "Адаптер нашёл контрпример за пять попыток, исходная модель пропустила",
    "hurt": "Исходная модель нашла контрпример за пять попыток, адаптер пропустил",
    "both_missed": "Обе модели исчерпали пять попыток",
    "both_succeeded": "Обе модели нашли контрпример за пять попыток",
}


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
            yield row


def nonempty_string(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing string field {field!r}")
    return value


def sha256_field(row, field):
    digest = nonempty_string(row, field)
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"Invalid digest in {field}")
    return digest


def read_plan(rows):
    plan = {}
    splits = set()
    for row in rows:
        pair = nonempty_string(row, "pair_id")
        if pair in plan:
            raise ValueError(f"Duplicate pair in plan: {pair}")
        plan[pair] = nonempty_string(row, "problem_id")
        splits.add(nonempty_string(row, "split"))
    if not plan or len(splits) != 1 or not splits <= {"validation", "test"}:
        raise ValueError("Expected a nonempty cohort from one validation or test split")
    return plan, splits.pop()


def read_scores(rows, model, plan, split):
    scores = {}
    protocols = set()
    infra_errors = Counter()
    for row in rows:
        pair = nonempty_string(row, "pair_id")
        attempt = row.get("attempt")
        if row.get("model") != model or pair not in plan:
            raise ValueError(f"Unexpected pair or arm: {pair}, {row.get('model')}")
        if row.get("problem_id", plan[pair]) != plan[pair] or row.get("split", split) != split:
            raise ValueError(f"Scored task or split differs from the frozen cohort at {pair}")
        if type(attempt) is not int or attempt not in ATTEMPTS:
            raise ValueError(f"Invalid candidate index for {pair}: {attempt!r}")
        slot = (pair, attempt)
        protocols.add((sha256_field(row, "protocol_sha256"), sha256_field(row, "judge_sha256")))
        verdict = row.get("verdict")
        if verdict not in TERMINAL and verdict != INFRA:
            raise ValueError(f"Unknown verdict at {slot}: {verdict!r}")
        if type(row.get("seed")) is not int or not isinstance(row.get("stdin"), str):
            raise ValueError(f"Missing exact stdin or decoding seed at {slot}")
        if verdict != INFRA and row.get("valid") is not (verdict != "invalid_input"):
            raise ValueError(f"Inconsistent validity at {slot}")
        history = row.get("infrastructure_history", [])
        if not isinstance(history, list):
            raise ValueError(f"Invalid infrastructure history at {slot}")
        if history or verdict == INFRA:
            infra_errors[slot] += max(len(history), 1)
        if slot in scores:
            previous = scores[slot]
            if ((previous["seed"], previous["stdin"]) != (row["seed"], row["stdin"])
                    or previous["verdict"] != INFRA):
                raise ValueError(f"Repeated terminal score or changed sample at {slot}")
        scores[slot] = row
    return scores, protocols, infra_errors


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "percent": 100 * numerator / denominator}


def pair_result(rows):
    return {
        "success_at_1": rows[0]["verdict"] == SUCCESS,
        "success_at_5": any(row["verdict"] == SUCCESS for row in rows),
        "valid_candidates": sum(row["valid"] for row in rows),
        "attempts": rows,
    }


def example(rows):
    """Show earliest hit, otherwise the first proposed input; keep raw strings intact."""
    chosen = next((row for row in rows if row["verdict"] == SUCCESS), rows[0])
    keys = ("attempt", "seed", "stdin", "verdict", "detail", "expected", "stdout")
    return {key: chosen.get(key) for key in keys}


def summarize(plan_rows, scored_rows):
    plan, split = read_plan(plan_rows)
    arms = list(scored_rows)
    if set(arms) not in ({"coder_next"}, {"base"}, {"base", "adapter"}, {"base", "adapter", "adapter_statement_only"}):
        raise ValueError("Expected a stand-alone Coder Next run or the paired base/adapter protocol")
    totals, slots, protocols, pending = {}, {}, set(), []
    for arm, source in scored_rows.items():
        scores, arm_protocols, infra = read_scores(source, arm, plan, split)
        slots[arm] = scores
        protocols.update(arm_protocols)
        totals[arm] = {
            "infrastructure_failures": sum(infra.values()),
            "affected_slots": len(infra),
            "verdict_counts": dict(sorted(Counter(row["verdict"] for row in scores.values()).items())),
            "invalid_input_reasons": dict(sorted(Counter(
                row.get("detail", "unspecified") for row in scores.values() if row["verdict"] == "invalid_input"
            ).items())),
        }
        for pair in sorted(plan):
            for attempt in ATTEMPTS:
                row = scores.get((pair, attempt))
                if row is None or row["verdict"] == INFRA:
                    item = {"model": arm, "pair_id": pair, "attempt": attempt}
                    if row is None:
                        pending.append(dict(item, reason="missing_score"))
                    else:
                        pending.append(dict(item, reason=INFRA, seed=row["seed"], stdin=row["stdin"]))
    if len(protocols) > 1:
        raise ValueError("Conflicting generation protocols or judge revisions across candidates")
    reference = "coder_next" if "coder_next" in slots else "base"
    for arm in slots.keys() - {reference}:
        for slot in slots[reference].keys() & slots[arm].keys():
            if slots[reference][slot]["seed"] != slots[arm][slot]["seed"]:
                raise ValueError(f"Unpaired random seeds at {slot}")
    protocol_sha256, judge_sha256 = next(iter(protocols), (None, None))
    summary = {
        "status": "incomplete" if pending else "complete", "split": split,
        "pairs": len(plan), "problems": len(set(plan.values())), "attempts_per_pair": len(ATTEMPTS),
        "protocol_sha256": protocol_sha256, "judge_sha256": judge_sha256,
        "arms": totals, "pending_slots": len(pending),
    }
    per_pair = []
    if pending:
        return summary, per_pair, pending

    examples, transitions = {}, Counter()
    for pair, problem in sorted(plan.items()):
        record = {"pair_id": pair, "problem_id": problem}
        for arm in arms:
            rows = [slots[arm][pair, i] for i in ATTEMPTS]
            record[arm] = pair_result(rows)
        if "adapter" in slots:
            changes = {
                (False, True): "helped", (True, False): "hurt",
                (False, False): "both_missed", (True, True): "both_succeeded",
            }
            group = changes[record["base"]["success_at_5"], record["adapter"]["success_at_5"]]
            transitions[group] += 1
            if group not in examples:
                examples[group] = {
                    "pair_id": pair, "problem_id": problem,
                    **{arm: example(record[arm]["attempts"]) for arm in arms},
                }
        per_pair.append(record)
    for arm in arms:
        totals[arm]["metrics"] = {
            metric: ratio(sum(p[arm][metric] for p in per_pair),
                          len(plan) * (len(ATTEMPTS) if metric == "valid_candidates" else 1))
            for metric in METRICS
        }
    if "adapter" in slots:
        summary["delta_percentage_points"] = {
            m: totals["adapter"]["metrics"][m]["percent"] - totals["base"]["metrics"][m]["percent"]
            for m in METRICS
        }
        summary["paired_outcomes_at_5"] = {group: transitions[group] for group in GROUPS}
        summary["examples"] = examples
        if "adapter_statement_only" in slots:
            summary["code_effect_percentage_points"] = {
                m: totals["adapter"]["metrics"][m]["percent"] - totals["adapter_statement_only"]["metrics"][m]["percent"]
                for m in METRICS
            }
            summary["code_helped_at_5"] = sum(
                row["adapter"]["success_at_5"] and not row["adapter_statement_only"]["success_at_5"]
                for row in per_pair
            )
            summary["code_hurt_at_5"] = sum(
                row["adapter_statement_only"]["success_at_5"] and not row["adapter"]["success_at_5"]
                for row in per_pair
            )
    else:
        summary["examples"] = {}
        for record in per_pair:
            for row in record[reference]["attempts"]:
                category = row.get("detail", "invalid_input") if row["verdict"] == "invalid_input" else row["verdict"]
                summary["examples"].setdefault(category, {
                    "pair_id": record["pair_id"], "problem_id": record["problem_id"], reference: example([row]),
                })
    return summary, per_pair, pending


def markdown(summary):
    lines = ["# Генерация контрпримеров", "",
             f"Выборка `{summary['split']}` содержит {summary['pairs']} пар "
             f"и {summary['problems']} уникальных задач. Бюджет составляет пять попыток на пару.", ""]
    if summary["status"] == "incomplete":
        lines.append(f"Ожидают проверки {summary['pending_slots']} позиций. Их список в `pending.jsonl`.")
    else:
        arms = summary["arms"]
        header = ["Метрика", "Coder Next" if "coder_next" in arms else "Base"] + (["LoRA", "Разница, п. п."] if "adapter" in arms else [])
        lines.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for metric, label in zip(METRICS, LABELS):
            cells = [label]
            for arm in ["base", "adapter", "coder_next"]:
                if arm in arms:
                    m = arms[arm]["metrics"][metric]
                    cells.append(f"{m['numerator']}/{m['denominator']} ({m['percent']:.2f}%)")
            if "adapter" in arms:
                cells.append(f"{summary['delta_percentage_points'][metric]:+.2f}")
            lines.append("| " + " | ".join(cells) + " |")
        if "adapter_statement_only" in arms:
            lines.extend(["", "## Помог ли адаптеру исходник решения?", "",
                          "| Метрика | Только условие | Условие и код | Эффект кода, п. п. |",
                          "|---|---:|---:|---:|"])
            for metric, label in zip(METRICS, LABELS):
                cells = [label]
                for arm in ("adapter_statement_only", "adapter"):
                    m = arms[arm]["metrics"][metric]
                    cells.append(f"{m['numerator']}/{m['denominator']} ({m['percent']:.2f}%)")
                cells.append(f"{summary['code_effect_percentage_points'][metric]:+.2f}")
                lines.append("| " + " | ".join(cells) + " |")
            lines.extend(["", f"За пять попыток только с кодом удалось найти контрпример для "
                          f"{summary['code_helped_at_5']} решений, только по условию — для {summary['code_hurt_at_5']}."])
    for arm, stats in summary["arms"].items():
        lines.extend(["", f"### {arm}", "",
                      f"Сбоев инфраструктуры {stats['infrastructure_failures']}, "
                      f"затронутых позиций {stats['affected_slots']}.", "",
                      "| Вердикт | Кандидаты |", "|---|---:|"])
        lines.extend(f"| {k} | {v} |" for k, v in stats["verdict_counts"].items())
        if stats["invalid_input_reasons"]:
            lines.extend(["", "| Причина отклонения входа | Кандидаты |", "|---|---:|"])
            lines.extend(f"| {k} | {v} |" for k, v in stats["invalid_input_reasons"].items())
    if summary.get("examples"):
        lines.extend(["", "## Конкретные генерации"])
        for group, value in summary["examples"].items():
            lines.extend(["", f"### {GROUPS.get(group, group)}", "",
                          f"Пара `{value['pair_id']}`, задача `{value['problem_id']}`.", ""])
            for arm in summary["arms"]:
                lines.append(f"**{arm}**, попытка {value[arm]['attempt']}, вердикт `{value[arm]['verdict']}`.")
                # JSON escapes preserve final newlines and keep model text out of Markdown.
                payload = {key: value[arm][key] for key in ("stdin", "stdout", "expected")}
                if value[arm]["detail"]:
                    payload["detail"] = value[arm]["detail"]
                lines.extend(["", "    " + json.dumps(payload, ensure_ascii=False), ""])
    return "\n".join(lines).rstrip() + "\n"


def atomic_write(path, contents):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        try:
            file.write(contents)
            file.close()
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path, help="frozen validation/test prompt JSONL")
    parser.add_argument("--baseline", required=True, type=Path, help="scored base candidates JSONL")
    parser.add_argument("--adapter", type=Path, help="scored adapter candidates JSONL")
    parser.add_argument("--out", required=True, type=Path, help="report directory outside Git")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("Choose --out outside the source repository for raw artifacts")
    files = {"base": args.baseline}
    if args.adapter:
        files["adapter"] = args.adapter
    summary, per_pair, pending = summarize(read_rows(args.pairs), {k: read_rows(v) for k, v in files.items()})
    summary["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in dict(files, plan=args.pairs).items()
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("per_pair.jsonl", per_pair), ("pending.jsonl", pending)):
        atomic_write(args.out / name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    atomic_write(args.out / "summary.md", markdown(summary))
    atomic_write(args.out / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"{summary['status']}: {args.out / 'summary.md'}")
    return 0 if summary["status"] == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
