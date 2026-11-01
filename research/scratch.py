"""A randomly initialized Transformer reader of a mutable symbolic external memory.

This is deliberately a small controlled experiment, not a general language model.
The deterministic lookup baseline exposes the task's algorithmic simplicity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from .common import ROOT, digest, metadata, write_json

OUT = ROOT / "research" / "runs" / "scratch"
MAX_LENGTH = 29
Q, SEP, ANS, ENTITY, RELATION, VALUE, VOCAB = 1, 2, 3, 4, 132, 140, 204


class MemoryReader(nn.Module):
    def __init__(self, width=96, layers=2, heads=4):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, width)
        self.position = nn.Embedding(MAX_LENGTH, width)
        self.blocks = [nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.0)
                       for _ in range(layers)]
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 64)

    def __call__(self, tokens):
        h = self.embedding(tokens) + self.position(mx.arange(tokens.shape[1]))
        mask = mx.where(tokens[:, None, None, :] != 0, 0.0, -1e9)
        for block in self.blocks:
            h = block(h, mask=mask)
        return self.output(self.norm(h[:, -1]))


def world(rng):
    keys = rng.sample(range(128 * 8), 8)
    facts = [[key // 8, key % 8, rng.randrange(64)] for key in keys]
    target = rng.randrange(8)
    return {"facts": facts, "target": target}


def encode(item, mode, rng):
    target = item["facts"][item["target"]]
    label = target[2]
    if mode == "indexed":
        records = [target]
    elif mode == "full":
        records = item["facts"]
    elif mode == "random":
        records = [rng.choice([fact for i, fact in enumerate(item["facts"]) if i != item["target"]])]
    elif mode == "counterfactual":
        label = (target[2] + 1 + rng.randrange(63)) % 64
        records = [[target[0], target[1], label]]
    elif mode == "none":
        records = []
    else:
        raise ValueError(mode)
    tokens = [Q, ENTITY + target[0], RELATION + target[1], SEP]
    for entity, relation, value in records:
        tokens.extend([ENTITY + entity, RELATION + relation, VALUE + value])
    tokens.extend([0] * (MAX_LENGTH - len(tokens) - 1))
    tokens.append(ANS)
    return tokens, label


def configure(seed):
    mx.set_memory_limit(2 * 1024**3)
    mx.set_cache_limit(64 * 1024**2)
    mx.random.seed(seed)
    return MemoryReader()


def train(seed, smoke_steps=None):
    protocol = json.loads((ROOT / "research/protocol.json").read_text())["method_2"]
    model = configure(seed)
    rng = random.Random(seed + 1100)
    optimizer = optim.Adam(learning_rate=0.001)
    steps = smoke_steps or protocol["steps"]
    name = f"smoke-{seed}" if smoke_steps else f"seed-{seed}"
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    report = {**metadata(), "seed": seed, "steps": steps,
              "parameters": sum(parameter.size for _, parameter in tree_flatten(model.parameters())),
              "training": [], "type": "symbolic Transformer classifier, random initialization"}

    def loss_fn(model, x, y):
        return nn.losses.cross_entropy(model(x), y, reduction="mean")

    gradient = nn.value_and_grad(model, loss_fn)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        examples = [encode(world(rng), "indexed" if rng.random() < .5 else "full", rng)
                    for _ in range(protocol["batch_size"])]
        x = mx.array([example[0] for example in examples])
        y = mx.array([example[1] for example in examples])
        loss, grads = gradient(model, x, y)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        if step == 1 or step % 100 == 0:
            record = {"step": step, "loss": loss.item(), "seconds": time.perf_counter() - started}
            report["training"].append(record)
            print(name, record, flush=True)
            write_json(path / "training.json", report)
    model.save_weights(str(path / "reader.safetensors"))
    report.update({"seconds": time.perf_counter() - started,
                   "mlx_peak_allocated_bytes": mx.get_peak_memory(),
                   "checkpoint_sha256": digest(path / "reader.safetensors"), "status": "complete"})
    write_json(path / "training.json", report)


def evaluate(seed):
    protocol = json.loads((ROOT / "research/protocol.json").read_text())["method_2"]
    path = OUT / f"seed-{seed}"
    model = configure(seed)
    model.load_weights(str(path / "reader.safetensors"))
    model.eval()
    rng = random.Random(91001)
    worlds = [world(rng) for _ in range(protocol["test_examples"])]
    report = {**metadata(), "seed": seed, "conditions": {}, "test_worlds_sha256":
              __import__('hashlib').sha256(json.dumps(worlds, separators=(",", ":")).encode()).hexdigest(),
              "checkpoint_sha256": digest(path / "reader.safetensors")}
    work = ROOT / "research/work"
    work.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.TemporaryDirectory(dir=work)
    database = Path(temporary.name) / "memory.sqlite3"
    db = sqlite3.connect(database)
    db.execute("PRAGMA cache_size=-1024")
    db.execute("PRAGMA mmap_size=0")
    db.execute("CREATE TABLE facts(world INTEGER, position INTEGER, entity INTEGER, relation INTEGER, value INTEGER, PRIMARY KEY(world,entity,relation))")
    db.executemany("INSERT INTO facts VALUES(?,?,?,?,?)",
                   ((i, pos, *fact) for i, item in enumerate(worlds) for pos, fact in enumerate(item["facts"])))
    db.commit()
    report["external_database_bytes"] = database.stat().st_size
    report["retrieval_note"] = "SQLite exact-key retrieval with benchmark-provided query keys; the neural model reads records but does not learn the index or choose the keys."
    for mode in ["indexed", "full", "random", "counterfactual", "none"]:
        noise = random.Random(91002)
        db.execute("SAVEPOINT condition")
        retrieval_started = time.perf_counter()
        examples = []
        for world_id, item in enumerate(worlds):
            queried = item["facts"][item["target"]]
            if mode == "none":
                examples.append(encode(item, mode, noise))
            elif mode in {"indexed", "counterfactual"}:
                if mode == "counterfactual":
                    updated = (queried[2] + 1 + noise.randrange(63)) % 64
                    db.execute("UPDATE facts SET value=? WHERE world=? AND entity=? AND relation=?",
                               (updated, world_id, queried[0], queried[1]))
                record = db.execute("SELECT entity,relation,value FROM facts WHERE world=? AND entity=? AND relation=?",
                                    (world_id, queried[0], queried[1])).fetchone()
                tokens, _ = encode({"facts": [record], "target": 0}, "indexed", noise)
                examples.append((tokens, updated if mode == "counterfactual" else queried[2]))
            else:
                records = db.execute("SELECT entity,relation,value FROM facts WHERE world=? ORDER BY position",
                                     (world_id,)).fetchall()
                tokens, _ = encode({"facts": records, "target": item["target"]}, mode, noise)
                examples.append((tokens, queried[2]))
        retrieval_seconds = time.perf_counter() - retrieval_started
        predictions = []
        started = time.perf_counter()
        for offset in range(0, len(examples), 64):
            batch = examples[offset:offset + 64]
            x = mx.array([example[0] for example in batch])
            predictions.extend(mx.argmax(model(x), axis=-1).tolist())
        labels = [example[1] for example in examples]
        report["conditions"][mode] = {"count": len(labels),
                                       "correct": sum(pred == label for pred, label in zip(predictions, labels)),
                                       "predictions": predictions, "labels": labels,
                                       "seconds": time.perf_counter() - started,
                                       "retrieval_and_encoding_seconds": retrieval_seconds}
        print(seed, mode, report["conditions"][mode]["correct"], "/", len(labels), flush=True)
        db.execute("ROLLBACK TO condition")
        db.execute("RELEASE condition")
    # Execute the transparent baseline rather than hard-coding its expected score.
    started = time.perf_counter()
    lookup_predictions, lookup_labels = [], []
    for world_id, item in enumerate(worlds):
        queried = item["facts"][item["target"]]
        lookup_predictions.append(db.execute("SELECT value FROM facts WHERE world=? AND entity=? AND relation=?",
                                             (world_id, queried[0], queried[1])).fetchone()[0])
        lookup_labels.append(queried[2])
    report["conditions"]["deterministic_lookup"] = {
        "correct": sum(prediction == label for prediction, label in zip(lookup_predictions, lookup_labels)),
        "count": len(worlds), "predictions": lookup_predictions, "labels": lookup_labels,
        "seconds": time.perf_counter() - started,
        "implementation": "Select fact matching query entity/relation; return its value directly."}
    report["mlx_peak_allocated_bytes"] = mx.get_peak_memory()
    write_json(path / "evaluation.json", report)
    db.close()
    temporary.cleanup()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "evaluate", "smoke"])
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.seed)
    else:
        train(args.seed, smoke_steps=2 if args.command == "smoke" else None)


if __name__ == "__main__":
    main()
