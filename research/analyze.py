"""Recompute all scores and uncertainty from raw saved predictions."""

import json
from pathlib import Path
import statistics
import time
import re

import numpy as np

from .common import ROOT, digest, wilson, write_json
from .policy_data import read_cases, rule_controller, score
from .format_repair import repair_output
from .exploratory_controls import first_record_control

RUNS = ROOT / "research/runs"
RESULTS = ROOT / "research/results"


def bootstrap(values, seed=77121, repetitions=10000):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions)
    for i in range(repetitions):
        rows = rng.integers(0, values.shape[0], size=values.shape[0])
        columns = rng.integers(0, values.shape[1], size=values.shape[1])
        samples[i] = values[np.ix_(rows, columns)].mean()
    return np.quantile(samples, [.025, .975]).tolist()


def describe(matrix):
    matrix = np.asarray(matrix, dtype=float)
    means = matrix.mean(axis=1)
    return {"mean": float(means.mean()), "seed_accuracies": means.tolist(),
            "seed_sd": float(means.std(ddof=1)) if len(means) > 1 else None,
            "cluster_bootstrap_95": bootstrap(matrix), "unique_cases": matrix.shape[1],
            "seed_count": matrix.shape[0],
            "individual_wilson_95": [wilson(int(row.sum()), len(row)) for row in matrix]}


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    cases = read_cases("test")
    groups = {"base_teacher": ["base-1.7B"], "base_student": ["base-0.6B"],
              "adapted_teacher": [f"teacher-{seed}" for seed in [11, 22, 33]],
              "distilled_student": [f"student-{seed}" for seed in [11, 22, 33]]}
    practical, matrices = {}, {}
    for group, names in groups.items():
        reports = [json.loads((RUNS / f"practical/evaluation-{name}.json").read_text()) for name in names]
        for report in reports:
            assert report["dataset_sha256"] == digest(ROOT / "research/datasets/policy/test.cases.jsonl")
            assert [row["id"] for row in report["records"]] == [case["id"] for case in cases]
            for row, case in zip(report["records"], cases):
                assert score(row["output"], case["target"]) == {key: row[key] for key in ["correct", "action_correct", "valid_json"]}
        matrix = np.array([[row["correct"] for row in report["records"]] for report in reports], dtype=float)
        matrices[group] = matrix
        summary = describe(matrix)
        summary["individual_wilson_95"] = [wilson(int(row.sum()), len(row)) for row in matrix]
        summary["valid_json"] = float(np.mean([[row["valid_json"] for row in report["records"]] for report in reports]))
        summary["action_accuracy"] = float(np.mean([[row["action_correct"] for row in report["records"]] for report in reports]))
        summary["exact_given_valid_json"] = summary["mean"] / summary["valid_json"] if summary["valid_json"] else None
        repaired = np.array([[score(repair_output(row["output"]), case["target"])["correct"] for row, case in zip(report["records"], cases)] for report in reports], dtype=float)
        summary["exploratory_format_repair"] = describe(repaired)
        summary["mlx_peak_allocated_bytes"] = [report["mlx_peak_allocated_bytes"] for report in reports]
        summary["amortized_batch_seconds_per_case"] = [sum(row["batch_seconds"] / row["batch_size"] for row in report["records"]) / len(cases) for report in reports]
        summary["partitions"] = {partition: describe(matrix[:, [i for i, case in enumerate(cases) if case["partition"] == partition]])
                                  for partition in ["iid", "ood"]}
        summary["categories"] = {category: describe(matrix[:, [i for i, case in enumerate(cases) if case["category"] == category]])
                                  for category in sorted({case["category"] for case in cases})}
        practical[group] = summary
    differences = {}
    for name, left, right in [("teacher_adaptation", "adapted_teacher", "base_teacher"),
                              ("student_distillation", "distilled_student", "base_student"),
                              ("student_minus_teacher", "distilled_student", "adapted_teacher")]:
        difference = matrices[left] - matrices[right]
        differences[name] = {"mean_difference": float(difference.mean()), "paired_cluster_bootstrap_95": bootstrap(difference)}
    differences["student_minus_teacher"]["retention_margin"] = -.05
    differences["student_minus_teacher"]["retention_supported"] = differences["student_minus_teacher"]["paired_cluster_bootstrap_95"][0] >= -.05
    start = time.perf_counter()
    rule_outputs = [json.dumps(rule_controller(case["state"])) for case in cases]
    rule_seconds = time.perf_counter() - start
    rule_correct = [score(output, case["target"])["correct"] for output, case in zip(rule_outputs, cases)]
    practical["deterministic_state_rules"] = {"correct": sum(rule_correct), "count": len(rule_correct),
                                             "wilson_95": wilson(sum(rule_correct), len(rule_correct)),
                                             "seconds_per_case": rule_seconds / len(cases),
                                             "outputs": rule_outputs}

    diagnostic_cases = read_cases("citation_permutation")
    diagnostic = {}
    primary_ids = [case["id"] for case in cases]
    source_columns = [primary_ids.index(case["id"]) for case in diagnostic_cases]
    for group, names in groups.items():
        reports = [json.loads((RUNS / f"practical/evaluation-{name}-citation_permutation.json").read_text()) for name in names]
        matrix = np.array([[row["correct"] for row in report["records"]] for report in reports], dtype=float)
        values_correct = []
        for report in reports:
            assert [row["id"] for row in report["records"]] == [case["id"] for case in diagnostic_cases]
            for row, case in zip(report["records"], diagnostic_cases):
                assert score(row["output"], case["target"])["correct"] == row["correct"]
                try:
                    output = json.loads(repair_output(row["output"]))
                    observed = re.sub(r"\s*\[S\d+\]\s*", "", output["input"]).strip()
                    expected = re.sub(r"\s*\[S\d+\]\s*", "", case["target"]["input"]).strip()
                    values_correct.append(output["action"] == "answer" and observed == expected)
                except (ValueError, KeyError, TypeError):
                    values_correct.append(False)
        diagnostic[group] = {**describe(matrix), "value_correct_ignoring_citation": float(np.mean(values_correct)),
                             "primary_same_cases_mean": float(matrices[group][:, source_columns].mean()),
                             "primary_same_cases_95": bootstrap(matrices[group][:, source_columns]),
                             "paired_change_from_primary_95": bootstrap(matrix - matrices[group][:, source_columns])}
    diagnostic["deterministic_state_rules"] = {"correct": sum(score(json.dumps(rule_controller(case["state"])), case["target"])["correct"] for case in diagnostic_cases), "count": len(diagnostic_cases)}

    scratch_reports = [json.loads((RUNS / f"scratch/seed-{seed}/evaluation.json").read_text()) for seed in [11, 22, 33]]
    first_record = first_record_control(scratch_reports[0]["test_worlds_sha256"])
    write_json(RESULTS / "exploratory-first-record.json", first_record)
    scratch = {}
    for mode in scratch_reports[0]["conditions"]:
        matrix = np.array([[p == y for p, y in zip(report["conditions"][mode]["predictions"], report["conditions"][mode]["labels"])] for report in scratch_reports], dtype=float)
        for report, row in zip(scratch_reports, matrix):
            assert int(row.sum()) == report["conditions"][mode]["correct"]
        scratch[mode] = describe(matrix)
    storage = {str(size): json.loads((RUNS / f"storage-{size}.json").read_text()) for size in [1000, 10000, 100000]}
    cpu = json.loads((RUNS / "practical/cpu-student-11.json").read_text())
    summary = {"practical": practical, "paired_differences": differences, "citation_diagnostic": diagnostic,
               "cpu_check": {key: value for key, value in cpu.items() if key != "records"}, "scratch": scratch,
               "exploratory_first_record": {key: value for key, value in first_record.items() if key not in {"predictions", "labels"}},
               "storage": {size: {k: value for k, value in report.items() if k != "records"} for size, report in storage.items()},
               "uncertainty": "Case-and-seed paired bootstrap, 10000 replicates, fixed seed 77121; conditional on this synthetic generator and device."}
    write_json(RESULTS / "summary.json", summary)
    print(json.dumps({"practical": {key: {k: v for k, v in value.items() if k in ['mean','seed_accuracies','cluster_bootstrap_95','correct','count']} for key, value in practical.items()},
                      "paired_differences": differences,
                      "scratch": {key: value['mean'] for key, value in scratch.items()}}, indent=2))


if __name__ == "__main__":
    main()
