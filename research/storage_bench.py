"""Warm-cache FTS routing experiment, streamed into a disk-backed SQLite index."""

import argparse
import json
from pathlib import Path
import random
import resource
import sqlite3
import statistics
import sys
import time

from .common import ROOT, metadata, write_json


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, int((len(values) - 1) * fraction))]


def run(count):
    folder = ROOT / "research/work/storage"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{count}.sqlite3"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}; move the previous benchmark DB first")
    db = sqlite3.connect(path)
    db.execute("PRAGMA cache_size=-8192")
    db.execute("PRAGMA mmap_size=0")
    db.executescript("""
      CREATE TABLE records(id INTEGER PRIMARY KEY, subject INTEGER NOT NULL, text TEXT NOT NULL);
      CREATE INDEX subject_index ON records(subject);
      CREATE VIRTUAL TABLE idx USING fts5(text,content='records',content_rowid='id');
    """)
    before = time.perf_counter()
    with db:
        db.executemany("INSERT INTO records(id,subject,text) VALUES(?,?,?)",
                       ((i + 1, i % 32, f"Subject{i % 32:02d} instrument E{i:07d} voltage {12 + i % 48} volts. "
                         "This is a synthetic technical reference; its identifier is unique within the benchmark corpus.")
                        for i in range(count)))
        db.execute("INSERT INTO idx(idx) VALUES('rebuild')")
    build_seconds = time.perf_counter() - before
    rng = random.Random(771)
    queries = rng.sample(range(count), min(200, count))
    records = []
    # Interleave conditions per query to avoid always warming one method first.
    modes = ["flat", "subject_filtered", "misrouted", "misrouted_fallback"]
    for query_index, target in enumerate(queries):
        keyword = f'"E{target:07d}" AND "voltage"'
        subject = target % 32
        for position in range(4):
            mode = modes[(position + query_index) % 4]
            start = time.perf_counter_ns()
            if mode == "flat":
                row = db.execute("SELECT rowid FROM idx WHERE idx MATCH ? ORDER BY bm25(idx) LIMIT 1", (keyword,)).fetchone()
            else:
                routed = subject if mode == "subject_filtered" else (subject + 1) % 32
                row = db.execute("SELECT idx.rowid FROM idx JOIN records r ON r.id=idx.rowid "
                                 "WHERE idx MATCH ? AND r.subject=? ORDER BY bm25(idx) LIMIT 1",
                                 (keyword, routed)).fetchone()
                if row is None and mode == "misrouted_fallback":
                    row = db.execute("SELECT rowid FROM idx WHERE idx MATCH ? ORDER BY bm25(idx) LIMIT 1", (keyword,)).fetchone()
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            records.append({"query_id": target, "mode": mode, "correct": bool(row and row[0] == target + 1),
                            "milliseconds": elapsed_ms})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    report = {**metadata(), "rows": count, "database_bytes": path.stat().st_size,
              "build_seconds": build_seconds, "process_peak_rss_bytes": peak,
              "cache": "Warm process/filesystem cache; not a cold SSD benchmark.",
              "summary": {}, "records": records}
    for mode in modes:
        rows = [row for row in records if row["mode"] == mode]
        timings = [row["milliseconds"] for row in rows]
        report["summary"][mode] = {"count": len(rows), "correct": sum(row["correct"] for row in rows),
                                    "p50_ms": statistics.median(timings), "p95_ms": percentile(timings, .95)}
    write_json(ROOT / f"research/runs/storage-{count}.json", report)
    db.close()
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, required=True)
    run(parser.parse_args().rows)
