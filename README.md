# Storage-Native Intelligence (SNI)

**A reproducible local-AI pilot study on an 8 GB consumer Mac.**

SNI explores a small model working with external evidence, tools and bounded
memory. The repository contains a working offline assistant, trained research
controllers, a tiny model trained from random weights, and reproducible results.
External-memory AI has substantial prior work; SNI is this project's name, not
a claim to have invented retrieval-augmented intelligence.

[Read the technical report](research/PAPER.md) · [Results JSON](research/results/summary.json) ·
[Reproduce](research/README.md) · [Artifact cards](research/MODEL_CARDS.md)

## Three methods, with explicit status

| Method | What exists | Status |
|---|---|---|
| I. Adaptation + smaller-student distillation | Three 1.7B teacher adapters, three 0.6B students, verified synthetic data, held-out tests | Trained and evaluated |
| II. From-scratch external-memory reader | Three 251,680-parameter symbolic Transformers, mutable SQLite memory and ablations | Trained and evaluated; not a language model |
| III. Retrieval-native general backbone | Matched-baseline study design and staged compute plan | Proposal only; no model or score |

## What the measured results say

- Primary structured action accuracy: **23.8% → 79.4%** for the 1.7B teacher,
  and **0.0% → 51.0%** for the 0.6B student.
- With format-only cleanup, the unmodified bases score **36.9%** and **10.0%**.
  The zero raw score is partly a formatting failure, not evidence of no reasoning ability.
- Three training seeds, 160 synthetic primary test states, an additional paired
  source-ID diagnostic, raw outputs and uncertainty estimates are included.
- The source-ID test and transparent-rule baseline are essential limitations;
  these scores do not establish broad research, mathematical or coding ability.
- **Student quality retention was not established** under the prespecified five-point margin.
- Source-ID permutation accuracy was **51.7%** for adapted teachers
  and **65.0%** for distilled students on the same 40 source-bearing cases.
- The scratch reader is a controlled symbolic experiment. Exact SQL lookup is
  also tested and needs no neural model.
- Training used the built-in M2 GPU. The MLX student CPU probe did not complete;
  the original assistant's llama.cpp CPU baseline is recorded separately. OS swap was enabled; this is
  not a swap-free 8 GB working-set claim.

![Primary policy results](research/results/policy_accuracy.png)
![Source-ID robustness](research/results/citation_robustness.png)

## Inspect the release without downloading base models

```sh
python3 -m unittest discover -s tests -v
python3 -m research.verify_artifacts
```

[Final trained artifacts](research/artifacts/) include weights, configurations,
training records, accepted/rejected distillation outputs and per-example tests.
Base Qwen weights are downloaded separately using pinned revisions and hashes.
No private documents or conversations are used in the research datasets.

## Run the original local assistant

With Python 3.12+ from the checkout:

```sh
python3 -m storage_ai setup
python3 -m storage_ai ingest ARCHITECTURE.md
python3 -m storage_ai serve
```

Open `http://127.0.0.1:8765`. Setup requires internet; local inference and document
search work offline afterwards. See [the app guide](APP_GUIDE.md) for importing
your own documents, CLI commands and limitations. The experimental adapters are
separate research artifacts; the general assistant has not been silently switched
to a narrow synthetic-task controller.

## Further research and compute support

The useful next step is independent replication and end-to-end evaluation on
real documents, math and coding tasks. [Method III](research/METHOD_III_PROPOSAL.md)
describes a larger retrieval-native study for which no accelerator budget was
allocated. Compute, evaluation work and carefully specified replications are
welcome through repository issues. No unrun method is presented as a successful
result, and additional compute would not guarantee the hypothesis.

Read [related work](research/RELATED_WORK.md), [the frozen protocol](research/protocol.json),
[dataset audit](research/DATA_AUDIT.md), [environment record](research/environment.json)
and [artifact cards](research/MODEL_CARDS.md) before interpreting the findings.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software/pilot report. Code and new
artifacts are Apache-2.0; Qwen-derived adapters retain the upstream Apache-2.0
license and attribution. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

This is an independent pilot technical report, not a peer-reviewed publication.
AI coding/research assistance is disclosed in the report. No external funding
or paid cloud accelerators were used for the reported experiments.
