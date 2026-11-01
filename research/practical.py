"""Train, distill and evaluate pretrained research controllers using local MLX."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import time
import types

from .common import ROOT, digest, metadata, write_json
from .policy_data import DATA, read_cases, score

OUT = ROOT / "research" / "runs" / "practical"


def initialize():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import mlx.core as mx
    mx.set_memory_limit(3 * 1024**3)
    mx.set_cache_limit(128 * 1024**2)
    if os.environ.get("SNI_MLX_DEVICE") == "cpu":
        mx.set_default_device(mx.cpu)
    return mx


def model_path(size):
    return f"research/models/{size}"


def adapter_path(role, seed):
    return OUT / f"{role}-{seed}"


def train(role, seed):
    mx = initialize()
    from mlx_lm import lora
    from mlx_lm.tuner.callbacks import TrainingCallback
    size = "1.7B" if role == "teacher" else "0.6B"
    path = adapter_path(role, seed)
    path.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ROOT / "research/protocol.json").read_text())["method_1"]
    data = DATA if role == "teacher" else OUT / f"distilled-{seed}"
    config = dict(lora.CONFIG_DEFAULTS)
    config.update({"model": model_path(size), "train": True, "data": str(data.relative_to(ROOT)),
                   "seed": seed, "adapter_path": str(path.relative_to(ROOT)),
                   "num_layers": protocol["lora_layers"], "batch_size": 1,
                   "iters": protocol[f"{role}_iterations"], "learning_rate": protocol["learning_rate"],
                   "max_seq_length": protocol["sequence_length"], "val_batches": 8,
                   "steps_per_report": 20, "steps_per_eval": 60, "save_every": 60,
                   "mask_prompt": True, "grad_checkpoint": True,
                   "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 20.0}})
    started = time.perf_counter()
    report = {**metadata(), "role": role, "size": size, "seed": seed, "config": config,
              "dataset_sha256": digest(data / "train.jsonl"), "training": [], "validation": []}

    class Callback(TrainingCallback):
        def on_train_loss_report(self, info):
            report["training"].append(info)
            write_json(path / "training.json", report)

        def on_val_loss_report(self, info):
            report["validation"].append(info)
            write_json(path / "training.json", report)

    # lora.run in the pinned version replaces the supplied callback. Calling the
    # same train_model routine directly preserves local loss records without telemetry.
    import numpy as np
    from mlx_lm import load
    from mlx_lm.tuner.datasets import load_dataset
    np.random.seed(seed)
    args = types.SimpleNamespace(**config)
    model, tokenizer = load(args.model, trust_remote_code=False)
    train_set, valid_set, _ = load_dataset(args, tokenizer)
    lora.train_model(args, model, train_set, valid_set, Callback())
    report.update({"seconds": time.perf_counter() - started,
                   "mlx_peak_allocated_bytes": mx.get_peak_memory(),
                   "adapter_sha256": digest(path / "adapters.safetensors"), "status": "complete"})
    write_json(path / "training.json", report)


def run_cases(size, cases, adapter=None):
    mx = initialize()
    from mlx_lm import load, batch_generate
    from mlx_lm.sample_utils import make_sampler
    started = time.perf_counter()
    model, tokenizer = load(model_path(size), adapter_path=str(adapter) if adapter else None)
    mx.eval(model.parameters())
    loading = time.perf_counter() - started
    records = []
    for offset in range(0, len(cases), 4):
        batch = cases[offset:offset + 4]
        prompts = [tokenizer.apply_chat_template(case["messages"], add_generation_prompt=True,
                                                tokenize=True, enable_thinking=False) for case in batch]
        before = time.perf_counter()
        response = batch_generate(model, tokenizer, prompts, max_tokens=80,
                                  sampler=make_sampler(0), prefill_batch_size=2,
                                  completion_batch_size=4)
        elapsed = time.perf_counter() - before
        for case, text in zip(batch, response.texts):
            records.append({"id": case["id"], "category": case["category"],
                            "partition": case["partition"], "target": case["target"],
                            "output": text, **score(text, case["target"]),
                            "batch_seconds": elapsed, "batch_size": len(batch)})
        if offset % 40 == 0:
            print(f"{size} {adapter.name if adapter else 'base'}: {len(records)}/{len(cases)}", flush=True)
    info = {"loading_seconds": loading, "total_seconds": time.perf_counter() - started,
            "mlx_peak_allocated_bytes": mx.get_peak_memory(), "device": str(mx.default_device())}
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    return records, info


def evaluate(size, seed=None, variant="test"):
    cases = read_cases(variant)
    role = "teacher" if size == "1.7B" else "student"
    adapter = adapter_path(role, seed) if seed is not None else None
    records, info = run_cases(size, cases, adapter)
    name = f"{role}-{seed}" if seed is not None else f"base-{size}"
    report = {**metadata(), "name": name, "size": size, "seed": seed, **info,
              "dataset_sha256": digest(DATA / "test.cases.jsonl"), "records": records,
              "correct": sum(row["correct"] for row in records), "count": len(records)}
    if adapter:
        report["adapter_sha256"] = digest(adapter / "adapters.safetensors")
    report["variant"] = variant
    report["evaluation_cases_sha256"] = digest(DATA / f"{variant}.cases.jsonl")
    suffix = "" if variant == "test" else f"-{variant}"
    write_json(OUT / f"evaluation-{name}{suffix}.json", report)
    print(f"{name}: {report['correct']}/{report['count']}", flush=True)


def distill(seed):
    cases = read_cases("distill")
    records, info = run_cases("1.7B", cases, adapter_path("teacher", seed))
    root = OUT / f"distilled-{seed}"
    root.mkdir(parents=True, exist_ok=True)
    accepted, rejected = [], []
    for case, record in zip(cases, records):
        if record["correct"]:
            accepted.append({"messages": case["messages"] + [{"role": "assistant", "content": record["output"]}]})
        else:
            rejected.append(record)
    if len(accepted) < 32:
        raise RuntimeError("Fewer than 32 verified teacher examples. Do not silently substitute gold labels.")
    (root / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in accepted))
    # Validation labels are generator-verified and are never used as student training examples.
    (root / "valid.jsonl").write_bytes((DATA / "valid.jsonl").read_bytes())
    write_json(root / "distillation.json", {**metadata(), **info, "seed": seed,
                                           "accepted": len(accepted), "candidates": len(cases),
                                           "records": records, "rejected_count": len(rejected)})
    print(f"Verified teacher targets: {len(accepted)}/{len(cases)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("role", choices=["teacher", "student"])
    training.add_argument("--seed", type=int, required=True)
    distillation = commands.add_parser("distill")
    distillation.add_argument("--seed", type=int, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("size", choices=["1.7B", "0.6B"])
    evaluation.add_argument("--seed", type=int)
    evaluation.add_argument("--variant", choices=["test", "citation_permutation"], default="test")
    args = parser.parse_args()
    if args.command == "train":
        train(args.role, args.seed)
    elif args.command == "distill":
        distill(args.seed)
    else:
        evaluate(args.size, args.seed, args.variant)


if __name__ == "__main__":
    main()
