"""Sample exactly five independent candidates per frozen prompt and preserve raw text."""
import argparse
import json
import tempfile
from pathlib import Path

from model_io import CONFIG, attempt_seed, fingerprint, prompt_tokens, read_rows, runtime
from model_io import save_json, sha256_file, verify_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "pairs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path)
    args = parser.parse_args()
    import mlx.core as mx
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler

    base_id = fingerprint(verify_model(args.model_dir))
    adapter_id = None
    if args.adapter_dir:
        selected = json.loads((args.adapter_dir / "selection.json").read_text())
        adapter_id = sha256_file(args.adapter_dir / "adapters.safetensors")
        if selected["base_sha256"] != base_id or selected["adapter_sha256"] != adapter_id:
            raise ValueError("Adapter checksum or base identity mismatch")
        if selected["mode"] != "main":
            raise ValueError("Evaluation requires a checkpoint from the main run")
    arm = "adapter" if args.adapter_dir else "base"
    model, tokenizer = load(str(args.model_dir), adapter_path=str(args.adapter_dir) if args.adapter_dir else None)
    model.eval()
    prompts = [(r["pair_id"], prompt_tokens(tokenizer, r["messages"])) for r in read_rows(args.pairs)]
    cfg = CONFIG["generation"]
    if not prompts or any(len(ids) + cfg["max_tokens"] > CONFIG["context"] for _, ids in prompts):
        raise ValueError("Prompt set empty or exceeds context; filter before freezing both arms")
    protocol = {"base_sha256": base_id, "pairs_sha256": sha256_file(args.pairs),
                "template_sha256": fingerprint(tokenizer.chat_template), "context": CONFIG["context"],
                "generator_sha256": sha256_file(Path(__file__)),
                "tokenization_sha256": sha256_file(Path(__file__).with_name("model_io.py")),
                "seed": CONFIG["seed"], "generation": cfg, "runtime": runtime()}
    protocol_id = fingerprint(protocol)
    meta = {"protocol": protocol, "protocol_sha256": protocol_id, "model": arm, "adapter_sha256": adapter_id}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.out.with_suffix(args.out.suffix + ".meta.json")
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise ValueError("Output directory belongs to another configuration")
    if args.out.exists():
        raise FileExistsError(f"Completed output already exists: {args.out}")
    save_json(meta_path, meta)
    sampler = make_sampler(temp=cfg["temperature"], top_p=cfg["top_p"])
    # Atomic pair checkpoints survive a failed/aborted generation or truncated disk write.
    parts = args.out.with_suffix(args.out.suffix + ".parts")
    parts.mkdir(exist_ok=True)
    for pair_id, ids in prompts:
        path = parts / (fingerprint(pair_id) + ".json")
        if path.exists():
            rows = json.loads(path.read_text())
            if len(rows) == cfg["attempts"] and all(
                    (r["pair_id"], r["model"], r["protocol_sha256"], r["attempt"], r["seed"])
                    == (pair_id, arm, protocol_id, i, attempt_seed(pair_id, i))
                    for i, r in enumerate(rows, 1)):
                continue
            raise ValueError(f"Damaged pair checkpoint: {path}")
        rows = []
        for attempt in range(1, cfg["attempts"] + 1):
            seed = attempt_seed(pair_id, attempt)
            mx.random.seed(seed)
            stdin = generate(model, tokenizer, prompt=ids, sampler=sampler,
                             max_tokens=cfg["max_tokens"], verbose=False)
            rows.append({"pair_id": pair_id, "model": arm, "attempt": attempt, "seed": seed,
                         "stdin": stdin, "protocol_sha256": protocol_id})
        save_json(path, rows)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent,
                                     prefix=args.out.name + ".", delete=False) as report:
        for pair_id, _ in prompts:
            for row in json.loads((parts / (fingerprint(pair_id) + ".json")).read_text()):
                report.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(report.name).replace(args.out)


if __name__ == "__main__":
    main()
