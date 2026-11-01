# Reproducing the research

This is a single-device pilot with three proposed methods. Methods I and II
have trained artifacts and measured results. Method III is explicitly an unrun
proposal. Read [PAPER.md](PAPER.md), [RELATED_WORK.md](RELATED_WORK.md) and the
protocol/addenda before interpreting scores.

## Inspect without a GPU or model download

Python 3.12+ is enough to audit datasets, saved predictions and artifact hashes:

```sh
python3 -m unittest discover -s tests -v
python3 -m research.verify_artifacts
```

The original [protocol](protocol.json) was committed before training. Addenda
clarify implementation, statistics, CPU deployment and a source-ID diagnostic.
[DATA_AUDIT.md](DATA_AUDIT.md) records a duplicate test-state correction and the
unchanged training split hashes. No checkpoint was selected or retrained based
on held-out model results.

## Replay analysis from published artifacts

On a compatible Apple Silicon Mac, use Python 3.13 and the recorded package set:

```sh
python3.13 -m venv .venv-research
.venv-research/bin/python -m pip install -r research/requirements-macos.lock.txt
.venv-research/bin/python -m research.restore_artifacts
.venv-research/bin/python -m research.analyze
.venv-research/bin/python -m research.plot_results
```

The exact lock is macOS-specific. Statistical analysis needs NumPy, and plotting
needs Matplotlib; these two parts can also be run on other operating systems
with those dependencies. The training/inference scripts use MLX and were tested
only on the recorded Apple M2 host. No Linux training replication is claimed.

## Re-run inference on a published adapter

```sh
.venv-research/bin/python -m research.assets
.venv-research/bin/python -m research.restore_artifacts
.venv-research/bin/python -m research.practical evaluate 0.6B --seed 11
.venv-research/bin/python -m research.practical evaluate 0.6B --seed 11 --variant citation_permutation
.venv-research/bin/python -m research.cpu_validate
```

`research.assets` downloads only pinned public base-model files and verifies
their LFS SHA-256 or Git blob hash. It does not upload data. Base weights are not
included in this repository. Adapters must be used with the correct base model.

The primary policy evaluation uses the built-in GPU. `cpu_validate` sets the MLX
default device to CPU and uses a prespecified 32-case subset of the same test
suite. The original attempt did not complete its first batch promptly and was
stopped; no successful CPU deployment or accuracy result is claimed. A post-hoc
180-second timeout is now included for reproduction (see protocol addendum 5).

## Train all models again

Use a separate clean checkout or move old `research/runs` and generated storage
databases aside. The driver resumes completed markers, so restoring published
runs and then calling it will intentionally skip those completed experiments.

```sh
.venv-research/bin/python -m research.assets
.venv-research/bin/python -m research.policy_data
python3 -m unittest discover -s tests -v
.venv-research/bin/python -u -m research.run_all
.venv-research/bin/python -m research.analyze
.venv-research/bin/python -m research.plot_results
```

Runs are sequential to avoid loading multiple models at once. The suite trains
three 1.7B teacher adapters, three 0.6B student adapters from verified teacher
outputs, and three randomly initialized symbolic readers. Student training
examples that fail independent generator-based verification are discarded.
Validation is diagnostic; the fixed final checkpoint is always evaluated.

Research output is written under `research/runs`, model downloads under
`research/models`, and temporary databases under `research/work`. These paths
are ignored by Git. `research/package_artifacts.py` copies only final weights,
records, configs and sanitized logs into the public artifact folder.

## Measurement boundaries

- The host has 8 GB physical RAM, and OS swap was enabled and already in use.
  This is not a swap-free whole-system 8 GB working-set claim.
- MLX peak allocated memory, process RSS and physical RAM are different measures.
  They must not be added together or treated as interchangeable.
- Policy generation uses a batch of four; reported amortized time is not
  single-question interactive latency. Disk benchmark queries use warm caches.
- The student CPU-only MLX probe is incomplete; the original llama.cpp CPU
  benchmark is separate and must not be used to claim adapter deployment success.
- All primary task states are synthetic. Eight narrow action families and two
  wording partitions do not establish broad research, math or coding ability.
- The permutation diagnostic transforms 40 existing test cases. It does not
  increase the number of independent underlying test cases.
- A deterministic rule baseline and exact SQL lookup are deliberately included.
  A neural model is not necessary to solve those structured tasks.

The original application remains available through [APP_GUIDE.md](../APP_GUIDE.md).
The experimental adapters are separate artifacts and are not silently substituted
into the general assistant's answer-generation model.
