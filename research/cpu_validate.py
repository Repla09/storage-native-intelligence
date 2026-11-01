"""CPU deployment check on a prespecified balanced subset, not extra test evidence."""

import os
import time
import resource
import subprocess
import sys

from .common import metadata, write_json
from .policy_data import read_cases
from .practical import OUT, adapter_path, run_cases


def worker():
    os.environ["SNI_MLX_DEVICE"] = "cpu"
    cases = read_cases("test")
    subset = cases[:16] + cases[80:96]
    records, info = run_cases("0.6B", subset, adapter_path("student", 11))
    report = {**metadata(), **info, "name": "cpu-student-11", "records": records,
              "count": len(records), "correct": sum(row["correct"] for row in records),
              "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "scope": "Same 32 prespecified cases from the frozen test suite; deployment check only, not additional independent test data."}
    write_json(OUT / "cpu-student-11.json", report)
    print(f"CPU check: {report['correct']}/{report['count']}", flush=True)


def main():
    if "--worker" in sys.argv:
        worker()
        return
    started = time.perf_counter()
    child = subprocess.Popen([sys.executable, "-u", "-m", "research.cpu_validate", "--worker"])
    try:
        code = child.wait(timeout=180)
        if code:
            raise RuntimeError(f"CPU worker exited with code {code}")
    except subprocess.TimeoutExpired:
        child.terminate()
        child.wait(timeout=10)
        write_json(OUT / "cpu-student-11.json", {**metadata(), "name": "cpu-student-11",
                   "status": "incomplete_cpu_probe", "device": "Device(cpu, 0)",
                   "planned_cases": 32, "completed_cases": 0, "count": 32, "correct": None,
                   "records": [], "total_seconds": time.perf_counter() - started,
                   "process_peak_rss_bytes": None, "note": "Post-hoc 180-second execution cap; no completed accuracy report."})
        print("CPU probe did not complete within 180 seconds; no deployment-success claim.", flush=True)


if __name__ == "__main__":
    main()
