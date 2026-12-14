"""Run independent task sessions with a single physical request budget."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import uuid

from .agent import run_agent
from .dataset import TaskSet
from .engine import ExperimentEngine
from .generated import ExperimentTools, GeneratedContract
from .profile import SKILLS, TOOL_INSTRUCTIONS
from .runtime.artifacts import Artifacts
from .runtime.config import ROOT, configuration
from .runtime.providers import LLM_PROFILES
from .runtime.trace import Trace, utc
from .smoke import smoke


BUDGETS = ("max_calls", "shared_cases", "target_cases", "task_seconds")
BATCH_STOPS = {"cancelled", "insufficient_quota", "wall_budget"}
INCONCLUSIVE = {"case_budget", "llm_call_budget", "unqualified_contract", "wall_budget", "insufficient_quota"}
FORMAT = "universal-harness/1"


def fingerprint():
    """Hash only source/profile directories. A runs directory may be anywhere."""
    digest = hashlib.sha256()
    paths = ["harness_cli.py", "run-harness.sh", "sandbox/worker.py", "sandbox/Dockerfile", "sandbox/packages.lock",
             "harness/AGENTS.md", "harness/agents/search.agent.md", "harness/prompts/search-task.prompt.md",
             "harness/tools/experiments.py"]
    paths += [f"harness/{name}.py" for name in (
        "__init__", "agent", "student", "arguments", "batch", "contracts", "coverage", "dataset", "engine",
        "execution", "generated", "history", "profile", "smoke")]
    paths += [f"harness/runtime/{name}.py" for name in (
        "__init__", "artifacts", "config", "limits", "openrouter", "providers", "requests", "sandbox", "storage", "trace")]
    paths += [f"harness/skills/{name}/SKILL.md" for name in SKILLS]
    paths += [f"harness/instructions/{name}.instructions.md" for name in TOOL_INSTRUCTIONS]
    for name in sorted(paths):
        digest.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    return digest.hexdigest()


def search(task, cfg, files, trace, allowance, args):
    deadline = time.monotonic() + args.task_seconds
    task.save(files)
    contract = GeneratedContract()
    engine = ExperimentEngine(task, cfg, files, trace, max_shared=args.shared_cases, max_target=args.target_cases,
                              contract=contract, deadline=deadline)
    diagnostic = None
    agent = {}
    try:
        with engine:
            tools = ExperimentTools(engine, cfg, contract, deadline)
            with tools.helpers:
                agent = run_agent(tools, max_calls=allowance,
                                  model_config={**cfg["model"], "max_wall_seconds": args.task_seconds})
        reason = agent["stop_reason"]
    except KeyboardInterrupt:
        reason = "cancelled"
    except Exception as exc:
        reason = getattr(exc, "status", "infrastructure_error")
        diagnostic = str(exc)
    if not agent and (files.root / "agent/summary.json").is_file():
        agent = json.loads((files.root / "agent/summary.json").read_bytes())
    report = engine.report(reason)
    if reason == "cancelled":
        status = "cancelled"
    elif all(row["status"] == "verified" for row in report["solutions"].values()):
        status = "completed"
    elif reason in INCONCLUSIVE:
        status = "inconclusive"
    else:
        status = "error"
    if diagnostic:
        report["diagnostic"] = diagnostic
    for row in report["solutions"].values():
        if row["status"] not in {"verified", "error"}:
            row["status"] = "error" if status == "error" else "inconclusive"
    frozen = files.root / "contract/frozen.json"
    if frozen.is_file():
        report["frozen_sha256"] = hashlib.sha256(frozen.read_bytes()).hexdigest()
    return {**report, "status": status, "stop_reason": reason, "agent": agent}


def save_summary(files, batch):
    rows = [(pid, sid, row) for pid, result in batch["tasks"].items() for sid, row in result["solutions"].items()]
    counts = Counter(row["status"] for _, _, row in rows)
    batch["coverage"] = {status: counts[status] for status in ("verified", "inconclusive", "error", "unprocessed")}
    planned = batch["planned_pairs"]
    batch["processed_pairs"] = planned - counts["unprocessed"]
    batch["local_hsr"] = counts["verified"] / planned
    files.json("result.json", batch)
    lines = ["# Результаты поиска", "",
             f"Проверено локально {counts['verified']} из {planned} запланированных пар. "
             f"Обработано {batch['processed_pairs']}. Модель {batch['model']} ({batch['provider']}). "
             f"Физических обращений {batch['llm_calls']}.",
             "", "External validation unavailable.", "",
             "| Задача | Решение | Статус | Причина | Вход |", "|---|---|---|---|---|"]
    for pid, sid, row in rows:
        artifact = row.get("artifact")
        link = f"[stdin](tasks/{pid}/{artifact})" if artifact else "—"
        reason = row.get("failure_type") or row.get("stop_reason") or "—"
        lines.append(f"| {pid} | {sid} | {row['status']} | {reason} | {link} |")
    files.bytes("summary.md", ("\n".join(lines) + "\n").encode())


def inventory(args, config):
    root = args.dataset
    if args.tasks:
        ids = args.tasks
    else:
        ids = sorted(p.name for p in root.iterdir() if not p.is_symlink() and p.is_dir()
                     and (p / "statement.md").is_file())
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", pid) for pid in ids):
        raise ValueError("Expected distinct task directory names containing statement.md")
    selected = {}
    if args.submissions:
        if len(set(args.submissions)) != len(args.submissions):
            raise ValueError("Duplicate submission ID")
        for sid in args.submissions:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", sid):
                raise ValueError("Invalid submission ID")
            owners = [pid for pid in ids if sid.startswith(pid + "-") and any(
                (root / pid / (sid + ext)).is_file() for ext in (".cpp", ".py"))]
            if len(owners) != 1:
                raise ValueError(f"Unknown or ambiguous submission ID {sid}")
            selected.setdefault(owners[0], []).append(sid)
        ids = list(selected)
    tasks = [TaskSet.load(root / pid, config, selected.get(pid)) for pid in ids]
    return tasks, {t.problem_id: selected[t.problem_id] for t in tasks if t.problem_id in selected}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search for local algorithmic disagreements under a generated contract")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", type=Path, help="root containing task directories")
    group.add_argument("--smoke", action="store_true", help="two-turn synthetic check on the selected provider")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tasks", nargs="+", help="ordered task IDs (default: all tasks)")
    selection.add_argument("--submissions", nargs="+", help="explicit submission IDs")
    parser.add_argument("--llm", required=True, choices=LLM_PROFILES, help="provider and model for this run")
    parser.add_argument("--config", default=ROOT / "config.json", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--max-calls", type=int, default=100)
    parser.add_argument("--shared-cases", type=int, default=200)
    parser.add_argument("--target-cases", type=int, default=50)
    parser.add_argument("--task-seconds", type=int, default=600)
    args = parser.parse_args(argv)
    if min(getattr(args, key) for key in BUDGETS) <= 0:
        parser.error("budgets must be positive")
    try:
        config = configuration(args.config, harness=True, llm=args.llm)
        if args.smoke and (args.tasks or args.submissions):
            raise ValueError("Use task selection with --dataset")
        tasks, selected = inventory(args, config) if args.dataset else ([], {})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rid = uuid.uuid4().hex
    root = args.runs_dir.resolve() / rid
    root.mkdir(mode=0o700, parents=True)
    files = Artifacts(root)
    files.json("config.json", config)
    print(json.dumps({"run_id": rid, "report": str(root / "result.json")}), flush=True)
    if args.smoke:
        trace = Trace(rid, root, config)
        result = smoke(files, trace, config)
        result["langfuse"] = trace.finish(result["status"])
        files.json("result.json", result)
        return 0 if result["status"] == "verified" else 1

    batch = {"format": FORMAT, "run_id": rid, "started_at": utc(time.time()), "status": "running",
             "source_sha256": fingerprint(), "config_sha256": hashlib.sha256((root / "config.json").read_bytes()).hexdigest(),
             "provider": config["model"]["provider"], "model": config["model"]["model"], "route": args.llm,
             "external_validation": "external validation unavailable", "external_hsr": None,
             "selected_submissions": selected, "budgets": {k: getattr(args, k) for k in BUDGETS},
             "inventory": {t.problem_id: t.identity() for t in tasks},
             "planned_tasks": [t.problem_id for t in tasks], "planned_pairs": sum(len(t.submissions) for t in tasks),
             "tasks": {t.problem_id: {"status": "unprocessed", "solutions": {sid: {"status": "unprocessed"}
                       for sid in t.submissions}} for t in tasks}, "llm_calls": 0}
    save_summary(files, batch)
    stop = None
    for i, task in enumerate(tasks):
        remaining = args.max_calls - batch["llm_calls"]
        if remaining <= 0:
            stop = "llm_call_budget"
            break
        pid = task.problem_id
        folder = root / "tasks" / pid
        folder.mkdir(parents=True)
        task_files = Artifacts(folder)
        trace = Trace(f"{rid}-{pid}", folder, config)
        allowance = max(1, remaining // (len(tasks) - i))
        try:
            result = search(task, config, task_files, trace, allowance, args)
        except KeyboardInterrupt:
            result = {"status": "cancelled", "stop_reason": "cancelled"}
        except Exception as exc:
            result = {"status": "error", "stop_reason": "infrastructure_error", "diagnostic": str(exc)}
        rows = result.setdefault("solutions", {})
        for sid in task.submissions:
            rows.setdefault(sid, {"status": "error" if result["status"] == "error" else "inconclusive",
                                  "stop_reason": result["stop_reason"]})
        used = len(list((folder / "agent/calls").glob("*/request.json")))
        result.update(llm_calls=used, max_calls=allowance)
        task_files.json("result.json", result)
        result["langfuse"] = trace.finish(result["status"])
        task_files.json("result.json", result)
        batch["tasks"][pid] = result
        batch["llm_calls"] += used
        save_summary(files, batch)
        print(json.dumps({"problem": pid, "status": result["status"], "llm_calls": used,
                          "stop_reason": result["stop_reason"]}), flush=True)
        if result["stop_reason"] in BATCH_STOPS:
            stop = result["stop_reason"]
            break
    statuses = {result["status"] for result in batch["tasks"].values()}
    if stop == "cancelled":
        status = "cancelled"
    elif "error" in statuses or batch["coverage"]["error"]:
        status = "completed_with_errors"
    elif statuses == {"completed"}:
        status = "completed"
    else:
        status = "inconclusive"
    batch.update(status=status, stop_reason=stop or "inventory_processed", finished_at=utc(time.time()))
    for item in batch["tasks"].values():
        if item["status"] == "unprocessed":
            for row in item["solutions"].values():
                row["stop_reason"] = stop
    save_summary(files, batch)
    return 130 if status == "cancelled" else int(status == "completed_with_errors")
