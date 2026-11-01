"""CPU deployment check on a prespecified balanced subset, not extra test evidence."""

import os
import time
import resource

from .common import metadata, write_json
from .policy_data import read_cases
from .practical import OUT, adapter_path, run_cases


def main():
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


if __name__ == "__main__":
    main()
