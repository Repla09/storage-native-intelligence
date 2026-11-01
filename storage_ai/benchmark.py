"""Reproducible CPU throughput and task diagnostics; small suites are not capability claims."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

from .research import ask
from .runtime import ModelServer
from .setup import DEFAULT_MODEL, LOCK, ROOT, find_binary, sha256
from .store import Store


def system_info():
    info = {"os": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version()}
    if platform.system() == "Darwin":
        for key, field in [("hw.memsize", "physical_ram_bytes"),
                           ("machdep.cpu.brand_string", "cpu")]:
            value = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
            info[field] = int(value) if field.endswith("bytes") else value
    elif platform.system() == "Linux":
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                info["physical_ram_bytes"] = int(line.split()[1]) * 1024
        info["cpu"] = platform.processor()
    return info


def write_report(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def benchmark(model=DEFAULT_MODEL, threads=4, output=ROOT / "reports" / "baseline.json", progress=print):
    model = Path(model)
    binary = find_binary("llama-bench")
    command = [str(binary), "-m", str(model), "-t", str(threads), "-ngl", "0",
               "-dev", "none", "-p", "128", "-n", "32", "-r", "3", "-o", "json"]
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "system": system_info(),
              "model": {"path": str(model.resolve()), "bytes": model.stat().st_size,
                        "sha256": sha256(model)},
              "runtime_release": LOCK["runtime_release"], "backend": "CPU only",
              "threads": threads, "context_tokens": 4096,
              "limitations": ["Single device; macOS CPU results do not establish Linux performance.",
                              "Process RSS is sampled at roughly 250 ms, not an exact peak or total system RAM.",
                              "Startup measures process-to-health latency; OS file caches are not flushed.",
                              "No energy measurements; prompts are small diagnostic examples."]}
    progress("Measuring prompt processing and generation (3 repetitions)...")
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    log = Path(output).with_suffix(".llama-bench.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"llama-bench failed; see {log}")
    report["llama_bench_command"] = command
    report["llama_bench"] = json.loads(result.stdout)
    write_report(output, report)
    progress("Measuring local server startup and task latency...")
    requests = [
        ("general", "Explain why the sky appears blue in two sentences."),
        ("math", "Solve 3*x + 7 = 22. Give the value of x and one verification."),
        ("coding", "Write a Python function that returns the first duplicate in a list, or None. Keep it short."),
    ]
    with ModelServer(model, threads, log=Path(output).with_suffix(".server.log")) as server:
        report["server_command"] = server.command()
        report["startup_seconds"] = server.load_seconds
        report["tasks"] = []
        for category, prompt in requests:
            progress(f"Task: {category}")
            result = server.client.complete([{"role": "user", "content": prompt}], max_tokens=160)
            report["tasks"].append({"category": category, "prompt": prompt, **result})
            write_report(output, report)
        report["sampled_server_peak_rss_bytes"] = server.sampler.peak_bytes
        report["rss_samples"] = server.sampler.samples
    report["status"] = "complete"
    write_report(output, report)
    return report


def evaluate(model=DEFAULT_MODEL, threads=4, output=ROOT / "reports" / "evidence-evaluation.json",
             suite=ROOT / "eval" / "smoke.json", progress=print):
    suite = Path(suite)
    specification = json.loads(suite.read_text())
    db = ROOT / "data" / "evaluation.sqlite3"
    # Separate controlled fixtures from the user's actual knowledge database.
    with Store(db) as store:
        for document in specification["documents"]:
            store.ingest_text(document["text"], document["source"], document["title"])
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "system": system_info(),
                  "suite_sha256": sha256(suite), "model_sha256": sha256(Path(model)),
                  "runtime_release": LOCK["runtime_release"], "threads": threads,
                  "status": "running", "results": [],
                  "limitations": ["Tiny synthetic diagnostic suite, not a general intelligence benchmark.",
                                  "Exact-answer checks detect target strings, not all factual errors.",
                                  "Source ID validation does not establish citation support.",
                                  "No model-generated code is executed."]}
        with ModelServer(model, threads, log=Path(output).with_suffix(".server.log")) as server:
            report["server_command"] = server.command()
            for case in specification["cases"]:
                # Alternate ordering to reduce one-sided warm-cache advantages.
                modes = [False, True] if len(report["results"]) % 4 == 0 else [True, False]
                for retrieve in modes:
                    mode = "retrieval" if retrieve else "model_only"
                    progress(f"{case['id']}: {mode}")
                    result = ask(server.client, store, case["question"], retrieve=retrieve,
                                 steps=0, max_tokens=160)
                    matched = bool(re.search(case["answer_regex"], result["answer"], re.I))
                    expected_source = case.get("source")
                    returned = {s["source"] for s in result["sources"]}
                    record = {**result, "id": case["id"], "category": case["category"], "mode": mode,
                              "question": case["question"], "answer_match": matched,
                              "expected_source_retrieved": expected_source in returned if expected_source else None}
                    report["results"].append(record)
                    write_report(output, report)
            report["sampled_server_peak_rss_bytes"] = server.sampler.peak_bytes
        report["summary"] = {}
        for mode in ["model_only", "retrieval"]:
            rows = [r for r in report["results"] if r["mode"] == mode]
            report["summary"][mode] = {"answer_matches": sum(r["answer_match"] for r in rows),
                                       "cases": len(rows),
                                       "mean_seconds": statistics.mean(r["elapsed_seconds"] for r in rows)}
        report["status"] = "complete"
        write_report(output, report)
        return report
