"""Audit published training histories, PEFT files, and paired scores. No GPU or network."""

import json
import math
from decimal import Decimal
from metrics import HERE, MODELS, compute
from mining import fingerprint
from student_server import checked_adapter

RESULTS = HERE / "results"


def read(path):
    return json.loads(path.read_bytes())


def check(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent study records: {label}")


def training():
    data = read(HERE / "dataset.json")
    pools = [set(data[r]["per_task"]) for r in ("train", "dev", "grpo")]
    check(sum(map(len, pools)) == len(set.union(*pools)) == 80, "task overlap")
    for role in ("train", "dev", "grpo"):
        r = data[role]
        check(sum(r["per_task"].values()) == r["pairs"], role)
    sft = read(RESULTS / "sft_metrics.json")
    check(sft["data"]["train"]["pairs"] == 5120 and sft["data"]["dev"]["pairs"] == 80, "SFT sample")
    check(
        [c["condition"][0] for c in sft["conditions"]] == ["qv4", "qv16", "qkvo8", "alpha8", "lr1e4", "qv8"],
        "ablation grid",
    )
    early = None
    for run in sft["conditions"]:
        key, rank, _, layers, _ = run["condition"]
        check(run["trainable"] == rank * sum(dict(q=4096, k=2304, v=2304, o=4096)[p] for p in layers), key)
        record = read(RESULTS / (key + ".json"))
        hist = record.pop("history")
        check(record["completed"] and record | {"history_sha256": fingerprint(hist)} == run, key)
        n = 640 if key == "qv8" else 32
        check([x["step"] for x in hist] == list(range(1, n + 1)), key)
        check(all(math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"]) for x in hist), key)
        check(any(x["grad_norm"] > 0 for x in hist), key)
        tokens = [x["tokens"] for x in hist]
        early = early or tokens[:32]
        check(early == tokens[:32], "matched minibatch sizes")
        if key == "qv8":
            check(sum(tokens) == sft["data"]["train"]["tokens"], "target token count")
        check(
            [x["step"] for x in run["validation"]] == ([32, 160, 320, 480, 640] if key == "qv8" else [32]),
            key,
        )
        best = min(run["validation"], key=lambda x: x["nll"])
        check(best == {"nll": run["best_nll"], "step": run["best_step"]}, "checkpoint selection")
    policy = read(RESULTS / "grpo_metrics.json")
    check(policy["sft"] == sft["conditions"][-1]["sha256"] != policy["sha256"], "GRPO lineage")
    check(policy["seed"] == sft["seed"] == 20261208, "seed")
    check(policy["prompts"] == data["grpo"]["programs"] == 99 and policy["k"] == 8, "rollout")
    rew = policy["rewards"]
    total = sum(rew.values())
    check(set(rew) <= {"-1", "0", "1"} and total == 792, "reward counts")
    check(sum(int(k) * v for k, v in rew.items()) / total == policy["rollout_mean"], "reward mean")
    check(0 < policy["informative"] == sum(policy["by_task"].values()) <= 99, "informative groups")
    check(len(policy["updates"]) == math.ceil(policy["informative"] / 4), "GRPO update count")
    check(policy["initial_max_logp_error"] <= 0.05, "initial on-policy log probabilities")
    check(
        all(
            0 <= u["clip_fraction"] <= 1 and all(math.isfinite(v) for v in u.values())
            for u in policy["updates"]
        ),
        "GRPO update values",
    )
    validation = read(RESULTS / "validation.json")
    check(validation["selection"] == sft["selection"], "reloaded data")
    check(validation["sha256"] == {"sft": policy["sft"], "grpo": policy["sha256"]}, "reloaded adapters")
    check(
        math.isclose(validation["nll"]["sft"], sft["conditions"][-1]["best_nll"], abs_tol=1e-5),
        "reloaded NLL",
    )
    check(all(n["grpo_minus_sft"] > 0 for n in validation["frobenius"].values()), "weight change")
    print(
        "SFT and ablations verified, best step",
        sft["conditions"][-1]["best_step"],
        "GRPO updates",
        len(policy["updates"]),
    )


def scores():
    logs = read(HERE / "v2.json")
    usage = read(HERE / "usage.json")
    expected = {arm: checked_adapter(arm)[1] if arm in {"adapter", "sft", "grpo"} else None for arm in MODELS}
    for ds in ["atcoder", "codeforces"]:
        reference = logs[ds + "/coder_next"]["metadata"]["protocol"]
        for arm in MODELS:
            meta = logs[ds + "/" + arm]["metadata"]
            p = meta["protocol"]
            check(meta["model"] == arm and meta["adapter_sha256"] == expected[arm], arm)
            check(
                all(p[k] == reference[k] for k in ("pairs_sha256", "prompt_version", "seed", "generation")),
                ds,
            )
    stats = compute([HERE / name for name in ("next.csv", "small.csv", "trained.csv")])
    check(stats == read(HERE / "metrics.json"), "paired statistics")
    for arm in MODELS:
        counts = stats["pooled"]["counts"][arm]
        check(counts["attempts"] == 375 and 0 <= counts["at1"] <= counts["at5"] <= 75, arm)
        print(arm, "Success@1", counts["at1"], "Success@5", counts["at5"], "valid", counts["valid"])
    print("Next USD", sum(Decimal(r["cost_usd"]) for r in usage["by_platform"].values()))


if __name__ == "__main__":
    training()
    scores()
