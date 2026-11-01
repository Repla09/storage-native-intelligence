"""Post-hoc query-blind control on verified, fixed symbolic test worlds."""
import hashlib
import json
import random


def first_record_control(expected_hash):
    rng = random.Random(91001)
    worlds = []
    for _ in range(1024):
        keys = rng.sample(range(128 * 8), 8)
        facts = [[key // 8, key % 8, rng.randrange(64)] for key in keys]
        worlds.append({"facts": facts, "target": rng.randrange(8)})
    actual = hashlib.sha256(json.dumps(worlds, separators=(",", ":")).encode()).hexdigest()
    if actual != expected_hash:
        raise ValueError("Reconstructed test worlds do not match original evaluation")
    predictions = [item["facts"][0][2] for item in worlds]
    labels = [item["facts"][item["target"]][2] for item in worlds]
    return {"predictions": predictions, "labels": labels, "count": len(labels),
            "correct": sum(p == y for p, y in zip(predictions, labels)),
            "scope": "Post-hoc query-blind control: return first stored value, ignoring query.",
            "test_worlds_sha256": actual}
