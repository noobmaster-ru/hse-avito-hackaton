"""Download one immutable upstream snapshot, then create the shared local base."""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from model_io import CONFIG, runtime, save_json, sha256_file, verify_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args()
    base = CONFIG["base"]
    path = args.model_dir.resolve()
    if path.exists():
        verify_model(path)
        print(path)
        return
    from mlx_lm import convert
    from huggingface_hub import snapshot_download

    env = runtime()  # Fail on unusable Metal before the multi-GB download.
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < 12 * 1024**3:
        raise SystemExit("12 GiB free required for the pinned source and quantized model")
    snapshot = snapshot_download(base["repo"], revision=base["revision"],
                                 cache_dir=str(path.parent / "hf-cache"),
                                 allow_patterns=["*.json", "*.txt", "*.safetensors", "LICENSE"])
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "base"
        convert(snapshot, mlx_path=str(staged), quantize=True, q_bits=base["bits"],
                q_group_size=base["group_size"], dtype=base["dtype"])
        quant = json.loads((staged / "config.json").read_text())["quantization"]
        if (quant["bits"], quant["group_size"]) != (base["bits"], base["group_size"]):
            raise RuntimeError("Unexpected converted model config")
        hashes = {p.name: sha256_file(p) for p in sorted(staged.iterdir()) if p.is_file()}
        if not any(n.endswith(".safetensors") for n in hashes):
            raise RuntimeError("No converted weight files")
        save_json(staged / "base_manifest.json", {"base": base, "files": hashes, "runtime": env})
        os.rename(staged, path)
    print(path)


if __name__ == "__main__":
    main()
