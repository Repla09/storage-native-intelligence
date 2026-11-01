"""Publication figures derived exclusively from the machine-readable summary."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import ROOT


def bars(ax, labels, summaries, colors):
    values = np.array([summary["mean"] for summary in summaries])
    intervals = np.array([summary["cluster_bootstrap_95"] for summary in summaries])
    errors = np.maximum(0, np.stack([values - intervals[:, 0], intervals[:, 1] - values]))
    ax.bar(np.arange(len(labels)), values * 100, color=colors, width=.65,
           yerr=errors * 100, capsize=4, error_kw={"linewidth": 1.2})
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Exact accuracy (%)")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    for i, value in enumerate(values):
        ax.text(i, max(value * 100 + 3, intervals[i, 1] * 100 + 3), f"{value * 100:.1f}", ha="center", fontsize=9)


def main():
    root = ROOT / "research/results"
    data = json.loads((root / "summary.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    groups = ["base_teacher", "adapted_teacher", "base_student", "distilled_student"]
    labels = ["1.7B\nbase", "1.7B\nadapted", "0.6B\nbase", "0.6B\ndistilled"]
    colors = ["#9cb6c5", "#27728d", "#b9cba1", "#637e36"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    for ax, partition, title in zip(axes, [None, "iid", "ood"], ["All 160 states", "80 familiar-pattern states", "80 held-out-phrasing states"]):
        summaries = [data["practical"][group] if partition is None else data["practical"][group]["partitions"][partition] for group in groups]
        bars(ax, labels, summaries, colors)
        ax.set_title(title, fontsize=11)
        ax.axhline(100, color="#777", linestyle=":", linewidth=1)
    fig.suptitle("Method I · structured research actions", fontsize=14)
    fig.text(.5, .01, "Adapted models: 3 training seeds. Error bars: 95% case-and-seed bootstrap intervals. Synthetic task; rule baseline = 100%.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .94))
    for extension in ["png", "svg"]:
        fig.savefig(root / f"policy_accuracy.{extension}", dpi=220)
    plt.close(fig)

    modes = ["indexed", "full", "counterfactual", "random", "none", "deterministic_lookup"]
    labels = ["Indexed\n1 record", "Full\n8 records", "Updated\n1 record", "Irrelevant\n1 record", "No\nevidence", "Exact SQL\nlookup"]
    fig, ax = plt.subplots(figsize=(8.7, 4.5))
    bars(ax, labels, [data["scratch"][mode] for mode in modes], ["#27728d", "#719baa", "#637e36", "#bc9d83", "#b5b5b5", "#3c3c3c"])
    ax.axhline(100 / 64, color="#a14545", linestyle="--", linewidth=1, label="Uniform chance (1/64)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_title("Method II · randomly initialized symbolic memory reader", fontsize=13)
    fig.text(.5, .01, "1,024 fresh random worlds, 3 seeds. Exact lookup needs no neural model. This is not a general language-model benchmark.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for extension in ["png", "svg"]:
        fig.savefig(root / f"memory_ablation.{extension}", dpi=220)
    plt.close(fig)

    sizes = [1000, 10000, 100000]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for mode, color, name in [("flat", "#27728d", "Flat FTS5"), ("subject_filtered", "#637e36", "Correct metadata route"),
                              ("misrouted_fallback", "#aa6d3b", "Wrong route + fallback")]:
        axes[0].plot(sizes, [data["storage"][str(size)]["summary"][mode]["p95_ms"] for size in sizes],
                     marker="o", color=color, label=name)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Indexed records")
    axes[0].set_ylabel("Warm p95 query latency (ms)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=.2)
    for field, color, label in [("database_bytes", "#27728d", "Database"), ("process_peak_rss_bytes", "#637e36", "Peak process RSS (build + query)")]:
        axes[1].plot(sizes, [data["storage"][str(size)][field] / 1024**2 for size in sizes], marker="o", color=color, label=label)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Indexed records")
    axes[1].set_ylabel("MiB")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=.2)
    fig.suptitle("Storage routing measurements · one device, warm cache", fontsize=13)
    fig.text(.5, .01, "200 known-key synthetic queries per corpus. Metadata routing is not a learned hierarchical retriever. No cold-SSD or concurrent-inference claim.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .94))
    for extension in ["png", "svg"]:
        fig.savefig(root / f"storage_scaling.{extension}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
