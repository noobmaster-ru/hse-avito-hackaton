"""Package the source files shared by the Colab notebook and the Linux judge."""
import argparse
import base64
import json
import hashlib
import tempfile
import zipfile
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parent
PROJECT = EXPERIMENT.parents[1]
JUDGE_FILES = (
    "config.json", "harness/__init__.py", "harness/runtime/__init__.py",
    "harness/runtime/sandbox.py", "sandbox/Dockerfile", "sandbox/packages.lock", "sandbox/worker.py",
)
EXPERIMENT_FILES = (
    "README.md", "counterexample_sft_colab.ipynb", "bundle.py", "cuda_run.py", "generate.py",
    "inventory.py", "judge.py", "judge_sandbox.py", "mlx_config.json", "model_io.py", "prepare_model.py",
    "prepare_pairs.py", "report.py", "requirements-cuda.txt", "requirements-mlx.txt", "train.py",
    "validators.py", "test_inventory.py", "test_prepare_pairs.py", "test_cuda_run.py",
    "test_judge.py", "test_report.py", "test_validators.py",
    "trickybugs_colab.ipynb", "trickybugs.py", "test_trickybugs.py", "external_eval.py", "test_external_eval.py",
    "atcoder_oracles.py", "test_atcoder_oracles.py", "benchmark_score.py", "test_benchmark_score.py",
    "input_validity.py", "test_input_validity.py", "atcoder_extra.py", "test_atcoder_extra.py",
)


def make_bundle(out):
    if out.resolve().is_relative_to(PROJECT.parent):
        raise ValueError("Choose an archive path outside Git")
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = [PROJECT / name for name in JUDGE_FILES] + [EXPERIMENT / name for name in EXPERIMENT_FILES]
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".zip", delete=False) as pending:
        tmp = Path(pending.name)
    try:
        with zipfile.ZipFile(tmp, "w") as archive:
            for source in sorted(inputs):
                entry = zipfile.ZipInfo(source.relative_to(PROJECT.parent).as_posix())
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        if out.exists():
            if out.read_bytes() != tmp.read_bytes():
                raise FileExistsError(f"A different archive exists at {out}")
        else:
            tmp.rename(out)
    finally:
        tmp.unlink(missing_ok=True)
    return hashlib.sha256(out.read_bytes()).hexdigest()


def export_colab(dest, storage="drive"):
    """Emit one uploadable notebook with the exact source archive inside the collapsed setup cell."""
    if dest.suffix != ".ipynb" or dest.resolve() == (EXPERIMENT / "trickybugs_colab.ipynb").resolve():
        raise ValueError("Choose a separate .ipynb export path")
    notebook = json.loads((EXPERIMENT / "trickybugs_colab.ipynb").read_bytes())
    if storage == "runtime":
        setting = 'STORAGE = "drive"  # @param ["drive", "runtime"]\n'
        setup, = (c["source"] for c in notebook["cells"] if setting in c["source"])
        setup[setup.index(setting)] = setting.replace('= "drive"', '= "runtime"')
    elif storage != "drive":
        raise ValueError(f"Unknown notebook storage: {storage}")
    marker = 'SOURCE_ZIP_B64 = ""\n'
    cells = [c for c in notebook["cells"] if marker in c["source"]]
    if len(cells) != 1:
        raise ValueError("Missing or repeated source archive placeholder")
    with tempfile.TemporaryDirectory() as work:
        archive = Path(work) / "sft_code.zip"
        make_bundle(archive)
        payload = base64.b64encode(archive.read_bytes()).decode("ascii")
    source = cells[0]["source"]
    i = source.index(marker)
    source[i:i+1] = ["SOURCE_ZIP_B64 = (\n", *[f'    "{payload[j:j+100]}"\n'
                      for j in range(0, len(payload), 100)], ")\n"]
    data = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.read_bytes() != data:
            raise FileExistsError(f"A different notebook already exists at {dest}")
    else:
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as pending:
            tmp = Path(pending.name)
            try:
                pending.write(data)
                pending.close()
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    artifacts = parser.add_mutually_exclusive_group(required=True)
    artifacts.add_argument("--out", type=Path, help="ZIP for the Linux judge and legacy notebooks")
    artifacts.add_argument("--colab", type=Path, help="single self-contained TrickyBugs notebook")
    parser.add_argument("--storage", choices=("drive", "runtime"), default="drive", help="default result location for --colab")
    args = parser.parse_args()
    if args.out and args.storage != "drive":
        parser.error("--storage applies to --colab")
    if args.colab:
        print(export_colab(args.colab, args.storage), args.colab)
    else:
        print(make_bundle(args.out), args.out)
