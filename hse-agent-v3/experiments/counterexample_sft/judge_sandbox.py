"""Trusted host-side adapter for the contest harness's isolated Python worker."""
import base64
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HARNESS))
from harness.runtime.sandbox import Docker, Failure  # noqa: E402


class InfrastructureError(Exception):
    """The observation is unusable, and its exact request must be retried."""


def docker_text(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=30).strip()


def preflight():
    if platform.system() != "Linux":
        raise InfrastructureError("Run on the designated Linux host with local rootful Docker and cgroup v2.")
    controllers_path = Path("/sys/fs/cgroup/cgroup.controllers")
    if not controllers_path.is_file() or not {"cpu", "pids", "memory"} <= set(controllers_path.read_text().split()):
        raise InfrastructureError("Linux cgroup v2 must expose cpu, pids and memory.")
    try:
        # Docker context takes precedence over DOCKER_HOST when explicitly set.
        endpoint = os.environ.get("DOCKER_HOST")
        if os.environ.get("DOCKER_CONTEXT") or not endpoint:
            endpoint = docker_text("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
        if not endpoint.startswith("unix://"):
            raise InfrastructureError("The judge needs a local Unix Docker socket on the designated host.")
        info = json.loads(docker_text("info", "--format", "{{json .}}"))
        if str(info["CgroupVersion"]) != "2" or any("rootless" in x for x in info["SecurityOptions"]):
            raise InfrastructureError("The Docker daemon must be rootful and use cgroup v2.")
        settings = json.loads((HARNESS / "config.json").read_bytes())["sandbox"]
        settings["image"] = docker_text("image", "inspect", "--format", "{{.Id}}", settings["image"])
        return settings
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as err:
        raise InfrastructureError(f"Docker preflight failed: {err}") from err


def open_box(settings, cpu_seconds, memory_bytes, calls):
    if not math.isfinite(cpu_seconds) or cpu_seconds <= 0 or memory_bytes <= 0:
        raise ValueError("Missing or invalid contest resource limits.")
    settings = dict(settings)
    settings["wall_timeout_seconds"] = max(settings["wall_timeout_seconds"], 3 * cpu_seconds)
    # The per-pair host watchdog is separate from the per-execution CPU limit.
    budget = 60 + settings["build_seconds"] + calls * (settings["wall_timeout_seconds"] + 15)
    return Docker(settings, {"cpu": {"effective": cpu_seconds}, "memory": {"effective": memory_bytes}},
                  time.monotonic() + budget)


def _stream(record, name, data):
    try:
        record[name] = data.decode("utf-8")
    except UnicodeDecodeError:
        record[name] = data.decode("utf-8", errors="replace")
        record[name + "_b64"] = base64.b64encode(data).decode("ascii")


def observe(box, phase, data):
    execution = box.perform(phase, "submission", "py", data)
    metrics = execution.metrics
    status = execution.status
    if status == "cancelled":
        raise KeyboardInterrupt
    if status in {"wall_budget", "sandbox_error"} or metrics.get("capture_incomplete") or not metrics.get("executed", True):
        raise InfrastructureError(f"{phase}: {status}; {metrics.get('diagnostic', '')}")
    if status == "runtime_error" and phase == "build":
        status = "compilation_error"
    elif status == "unknown":
        status = "abnormal_exit"
    elif status == "local_limit" and metrics["wall_seconds"] >= metrics["wall_limit_seconds"] and not any(
        metrics.get(key) for key in ("work_space_exhausted", "stdout_truncated", "stderr_truncated", "pids_limit_hits")
    ):
        status = "wall_timeout"
    elif status == "success" and (metrics["exit_code"] != 0 or metrics.get("signal") or metrics.get("stdout_truncated")):
        raise InfrastructureError(f"{phase}: inconsistent completion evidence")
    record = {"verdict": status, "metrics": metrics}
    _stream(record, "stdout", execution.stdout)
    _stream(record, "stderr", execution.stderr)
    return record


def retry_infrastructure(action, retries):
    history = []
    for _ in range(retries + 1):
        try:
            result = action()
            result["infrastructure_history"] = history
            return result
        except (InfrastructureError, Failure, OSError, subprocess.SubprocessError) as err:
            history.append({"type": type(err).__name__, "detail": str(err)})
    return {"verdict": "infrastructure_error", "infrastructure_history": history}
