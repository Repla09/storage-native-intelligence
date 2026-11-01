# SNI: Resource-Bounded External-Memory AI on an 8 GB Consumer Device

Repla09 · Independent software/research project · 1 November 2026
Technical report and reproducible pilot study; not peer reviewed.

## Abstract

We investigate whether bounded external evidence and compact learned components
can support local research workflows on consumer hardware. SNI (Storage-Native
Intelligence) is the name of this experimental program, not a claim to invent
retrieval-augmented or external-memory AI. We report two trained approaches and
an explicitly unrun third proposal. Method I adapts a quantized 1.7B research-action
controller and distills verified outputs into a quantized 0.6B student. Across
three training seeds, primary exact structured-action accuracy is
79.4% for the adapted teacher and
51.0% for the student, versus
23.8% and 0.0% for their
unmodified bases. Method II trains a 251,680-parameter
symbolic Transformer reader from random weights and ablates its evidence source.
Source-ID permutation, deterministic rules, exact SQL lookup and metadata-routing
controls restrict the interpretation of favorable scores. These small synthetic
experiments characterize format learning, evidence access and failure modes;
they do not demonstrate broad research competence or a new general intelligence
architecture. All final checkpoints, predictions, protocols and analysis code
are released.

## 1. Motivation and prior work

A useful local assistant must decide what it needs to look up, retrieve limited
evidence, use tools when appropriate and avoid inventing missing facts. External
storage can expand accessible material, but does not itself supply reasoning.
Potential applications include offline technical references, versioned coding
documentation and calculations grounded in local material. Real deployments in
those settings are not validated by the present synthetic benchmark.

The core ideas have substantial precedent: [kNN-LM](https://arxiv.org/abs/1911.00172),
[RAG](https://arxiv.org/abs/2005.11401), [RETRO](https://arxiv.org/abs/2112.04426),
[Memorizing Transformers](https://arxiv.org/abs/2203.08913) and
[Atlas](https://arxiv.org/abs/2208.03299) investigate external retrieval/memory;
[ReAct](https://arxiv.org/abs/2210.03629),
[Toolformer](https://arxiv.org/abs/2302.04761) and
[Agent Distillation](https://arxiv.org/abs/2505.17612) address action/tool behavior.
[MemGPT](https://arxiv.org/abs/2310.08560),
[Titans](https://arxiv.org/abs/2501.00663) and
[Engram](https://arxiv.org/abs/2601.07372) provide further memory-system and
memory-native modeling context. We do not reproduce their full evaluations or
claim an algorithmic advance over them. [RELATED_WORK.md](RELATED_WORK.md)
specifies the relationship of this pilot to those approaches.

The contribution is an inspectable low-resource experimental package with
counter-controls and explicit boundaries, rather than a new claim that knowledge
can reside outside weights.

## 2. Hardware, protocol and provenance

All runs used one Apple M2 with 8 GB physical RAM and macOS 27.0.1. Training and
primary neural evaluations used the integrated GPU through MLX; the original
assistant baseline used CPU inference, and a separate trained-student deployment
check explicitly uses CPU. These timings must not be compared as though all
backends were identical. OS swap was enabled and already in use. We do not claim
a swap-free whole-system working set below 8 GB.

The original protocol was committed as `8db12a0` before training. Addenda describe
previously unspecified implementation choices, statistical interpretation,
logging, disk-backed controls and the source-ID diagnostic. One duplicate
arithmetic prompt was replaced before held-out evaluation; training, validation
and distillation split hashes were unchanged. See [DATA_AUDIT.md](DATA_AUDIT.md).
Some addenda were committed while the first baseline evaluation was running but
before its results were inspected; those timing boundaries are stated explicitly.

All three teacher/student pairs and all three scratch readers were trained before
held-out model evaluation. Fixed final checkpoints were used. No test-result-based
checkpoint selection, retraining, seed exclusion or hyperparameter tuning was
performed. Package versions and device/swap observations are in
[environment.json](environment.json); base revisions and hashes are in
[models.lock.json](models.lock.json). Early research commits precede the addition
of the already existing application files to Git; use the complete release
checkout for reproduction.

## 3. Method I: adaptation and verified distillation

The bases are community affine 4-bit MLX conversions of Qwen3-1.7B and Qwen3-0.6B.
We adapt the last four blocks with rank-8 LoRA, scale 20, zero dropout, Adam at
1e-4, batch size one, a maximum sequence length of 384 and prompt-masked loss.
Teachers train for 120 updates and students for 180; seeds are 11, 22 and 33.
This is quantized LoRA adaptation, not a reproduction of QLoRA's NF4 scheme and
not language-model pretraining from scratch.

The generator creates 640 reference-policy-labeled training states, 80 validation states,
320 distillation candidates and 160 primary test states. Eight families cover
supported facts, missing facts, arithmetic tool calls, verified calculations,
conflicting evidence, exhausted search, versioned coding documentation and a
reference requiring a follow-up search. Outputs must contain exactly an action
and argument. Search, calculate, answer and abstain are the available actions.

Each student uses only outputs from its corresponding adapted teacher that match
independent generator-defined action/argument labels. Accepted counts were
308, 297 and 312 of 320. Rejected outputs are preserved
in the artifacts; no gold-label fallback silently replaces rejected teacher data.
Validation is diagnostic and does not select checkpoints. Average teacher and
student training times were 117.6s
and 70.7s, respectively,
excluding teacher generation and evaluation. Maximum recorded MLX allocations
were 1.46 GiB
and 0.78 GiB.
These allocation counters are not total process or system RAM.

The primary test has 80 familiar-pattern states and 80 states combining held-out
phrasing with irrelevant/instruction-bearing evidence. Entities are disjoint
across splits. The second partition does not isolate wording shift from distractor
effects. Greedy generation is unconstrained by a JSON grammar, uses at most 80
output tokens and an inference batch of four. Malformed outputs count as failures.
Exact argument scoring is deliberately strict; improved formatting is a real part
of this metric and must not be mistaken for improved general reasoning.
The reference policy can reject alternative correct research strategies or
equivalent calculations. Exact action agreement is not an end-to-end task-success
metric or proof that the chosen action is optimal.

### 3.1 Primary results

| Model | Exact action + argument | 95% interval | Valid JSON contract | Familiar patterns | Held-out phrasing + distractors |
|---|---:|---:|---:|---:|---:|
| 1.7B unmodified | 23.8% | [17.8, 30.9] | 97.5% | 25.0% | 22.5% |
| 1.7B adapted teacher | 79.4% | [69.8, 89.2] | 100.0% | 90.4% | 68.3% |
| 0.6B unmodified | 0.0% | [0.0, 2.3] | 0.0% | 0.0% | 0.0% |
| 0.6B distilled student | 51.0% | [41.7, 60.4] | 99.4% | 83.3% | 18.8% |
| Deterministic state rules | 100.0% | See individual Wilson interval in summary | 100.0% | 100.0% | 100.0% |

![Structured-action results](results/policy_accuracy.png)

For adapted models the table averages three seeds on the same 160 cases; base
models have one deterministic decoding run. Seed means, standard deviations,
individual Wilson intervals, per-family results and exact raw predictions are
included in the machine-readable artifacts. The group intervals resample both
case IDs and paired training seeds for 10,000 replicates. They characterize this
generator and local optimization variability, not real-world task diversity.
Single-run base-model intervals use Wilson bounds, including when zero successes
would make a non-parametric bootstrap interval degenerate.

The student-minus-teacher exact-accuracy difference is
-28.33 percentage points, with paired 95% interval
[-44.4, -14.4] percentage points. The
prespecified retention margin was -5 percentage points. The prespecified retention criterion is not satisfied; preservation within five percentage points is not established.
Even a favorable retention result would concern this structured policy only.
The cheaper transparent rule controller solves every primary state; no neural
model is necessary for this restricted, known task grammar.

An **exploratory analysis added after inspecting outputs** extracts fenced JSON
and normalizes existing citation brackets/spacing without consulting target
labels, inventing missing IDs or changing action meanings. These alternative
scores show how much strict formatting contributes to the result:

| Model | Original strict score | Format-only cleanup |
|---|---:|---:|
| 1.7B unmodified | 23.8% | 36.9% |
| 1.7B adapted teacher | 79.4% | 79.4% |
| 0.6B unmodified | 0.0% | 10.0% |
| 0.6B distilled student | 51.0% | 51.0% |

In particular, the unmodified 0.6B model's zero strict score does not mean it
cannot read or reason. Many of its outputs were JSON inside Markdown fences,
and there were additional policy/argument mismatches. See
[EXPLORATORY_ANALYSES.md](EXPLORATORY_ANALYSES.md). The original primary scores and
checkpoints have not been changed.

### 3.2 Source-ID robustness diagnostic

The primary generator always labels supported document answers with S1. Before
inspecting held-out outputs, we declared a diagnostic that remaps all document
IDs to unique random S100–S999 identifiers in the 40 supported/coding cases.
Contents, ordering, values and checkpoints are unchanged. These are paired
transformations of existing cases, not 40 additional independent tasks.

| Model | Original IDs, same 40 cases | Randomized IDs: exact value + citation | Value correct after format cleanup, ignoring citation |
|---|---:|---:|---:|
| 1.7B unmodified | 0.0% | 0.0% | 20.0% |
| 1.7B adapted teacher | 54.2% | 51.7% | 51.7% |
| 0.6B unmodified | 0.0% | 0.0% | 50.0% |
| 0.6B distilled student | 56.7% | 65.0% | 65.0% |
| Deterministic rules using IDs from state | 100.0% | 100.0% | 100.0% |

![Citation-ID robustness](results/citation_robustness.png)

This diagnostic limits any interpretation that high primary accuracy establishes
general source binding. A returned value can be correct while its citation is
wrong. Citation-ID validity alone also does not establish semantic support for
an open-ended answer. Future training should randomize source identifiers and
source ordering and use a fresh held-out set; we do not retrain to repair this
test in the reported study.

The observed permutation results do **not** show a consistent citation-specific
collapse in the trained models: their value-only accuracy equals their exact
value-plus-citation accuracy here. Their source-bearing primary performance was
already limited, and the student mean rises rather than falls under ID changes.
Thus low scores must not be automatically attributed to a source-ID shortcut.
The clearer student failure is the familiar-pattern to held-out-phrasing/distractor
gap: 83.3% versus
18.8%. This benchmark
cannot isolate which of those jointly changed features causes that gap.

### 3.3 CPU deployment check

A CPU-only probe of student seed 11 on the prespecified 32-case subset
(indices 0:16 and 80:96) did not complete its first batch promptly. Stop was
requested after approximately 217 seconds, followed by process
termination. A native stack sample confirmed CPU QuantizedMatmul execution.
No completed CPU accuracy or peak-RSS result is claimed. The reproduction script
now includes a post-hoc 180-second cap, explicitly not a prespecified deployment
success threshold. See protocol addendum 5. Successful CPU deployment of these
MLX adapters remains unestablished; the original llama.cpp CPU baseline is a
separate completed measurement.

## 4. Method II: a new symbolic reader trained from random weights

This model has 251,680 parameters: two non-causal
Transformer encoder blocks, width 96, four heads, learned symbolic/position
embeddings and a 64-class value head. It is a classifier of retrieved symbolic
records, not an autoregressive natural-language model. Adam uses learning rate
1e-3, batch 64 and 1,200 updates per seed. Fresh random worlds are generated at
each batch, with a 50/50 mixture of one indexed record and eight-record contexts.
Mean training time was 14.97s.

The fixed test contains 1,024 fresh random worlds, each with eight unique
entity/relation keys and independently assigned values in 0–63. Worlds are
persisted in SQLite. Indexed retrieval receives the correct query key from the
benchmark; the neural reader does not learn the database index or choose keys.
Labels are retained independently from the benchmark world, not copied from a
retrieval result. Uniform chance is 1/64 (1.5625%). The same reader is tested with
indexed evidence, full context, an irrelevant record, no evidence and a changed
stored value without any weight update. The counterfactual control mutates the
SQLite value, evaluates against the new value and rolls the change back between
conditions. Exact SQL lookup is executed as a non-neural baseline.

| Evidence condition | Exact value accuracy | 95% case/seed bootstrap |
|---|---:|---:|
| indexed | 100.0% | [100.0, 100.0] |
| full | 14.0% | [11.8, 16.2] |
| random | 1.9% | [1.1, 2.7] |
| counterfactual | 100.0% | [100.0, 100.0] |
| none | 1.5% | [0.9, 2.1] |
| deterministic lookup | 100.0% | [100.0, 100.0] |

All-success bootstrap intervals are degenerate at 100%; this does not establish
a zero future error rate. Individual per-seed Wilson intervals are provided in
the summary (the lower bound for 1,024/1,024 is approximately 99.63%).

![Memory-reader ablations](results/memory_ablation.png)

The experiment measures access to arbitrary mutable facts and distractor handling
in a deliberately narrow setting. Exact SQL lookup solves it without a model.
It provides no evidence that this reader can understand language, reason about
math or write code. Favorable indexed-memory results must not be promoted as
proof that a new generally capable SNI architecture has been trained.
An exploratory query-blind first-record control achieves
13.1%
on the identical worlds. That control further limits interpreting the full-context
reader score as successful query-dependent record selection.

## 5. Disk-backed search and routing

A separate harness streams synthetic technical records into SQLite FTS5, with an
8 MiB SQLite cache and memory mapping disabled. Each corpus receives 200 known-key
queries. Conditions are flat FTS, a correct subject filter, an intentionally wrong
subject filter, and that wrong filter followed by a global fallback. Conditions
are interleaved per query. All timings are warm-cache observations on one device,
not cold SSD or concurrent neural-inference benchmarks. The routing filter is
metadata-based, not a learned hierarchical retriever.

| Records | Database MiB | Peak process RSS MiB, build + queries | Flat p95 ms | Correct route p95 ms | Wrong route + fallback p95 ms |
|---|---:|---:|---:|---:|---:|
| 1000 | 0.27 | 23.52 | 0.0393 | 0.0409 | 0.0592 |
| 10000 | 2.33 | 27.95 | 0.1855 | 0.1820 | 0.2043 |
| 100000 | 23.30 | 34.88 | 1.8318 | 1.8332 | 1.8812 |

![Storage measurements](results/storage_scaling.png)

Raw recall and timing records are released for every query. A forced wrong-route
condition is a routing stress test, not an estimate of real router error rates.
Fallback can recover missing results at additional query cost. These corpus sizes
and warm-cache measurements do not establish performance on terabytes or millions
of natural-language passages.

## 6. Method III: retrieval-native general modeling, unrun

The third method proposes training a compact general backbone jointly with
bounded external-memory access, language modeling, evidence selection, tools and
abstention. It must be compared with matched dense models and matched post-hoc
RAG, including all retrieval, index, encoder and I/O costs. RETRO, Atlas,
Memorizing Transformers and Engram are relevant precedents; the proposal is not
claimed as their replacement or the invention of memory-native modeling.

No large-scale model, checkpoint, benchmark score or cost estimate is reported
for this method. No paid accelerator budget was allocated. Funding or contributed
compute would support measured scaling pilots and matched, repeated evaluations;
funding alone would not establish the hypothesis. A detailed staged plan and
acceptance gate are in [METHOD_III_PROPOSAL.md](METHOD_III_PROPOSAL.md).

## 7. Limitations and practical next steps

The main limitations are one device, OS swap, a synthetic task grammar, three
training seeds, small held-out sets, structured rather than open-ended outputs,
source-ID conventions, bundled wording/distractor shifts, warm caches and no
energy measurements. There is no independently checked end-to-end math/coding
benchmark, broad human evaluation, cloud-retrieval experiment or persistence/
self-improvement result in this study. The primary generator and its verifiers
share task assumptions; transparent rules are therefore a necessary control.

The next useful study should employ heterogeneous real documents, randomized
source/version conventions, independent human or execution-based answer checks,
network-failure tests and fresh held-out tasks. Training should be evaluated
against prompt/format-repair baselines as well as learned controllers. A model's
failure on current diagnostic cases must not be repaired and then rescored on
the same cases as if they were unseen.

## 8. Reproducibility, funding and authorship

[README.md](README.md) provides replay and training commands. Final adapters,
scratch-reader weights, accepted/rejected teacher outputs, model/dataset hashes,
protocol commits, sanitized stdout and per-example predictions are published
under [artifacts](artifacts/). Numerical summary and plotting code regenerate
the tables and figures. Absolute development checkout paths in published legacy
app reports are replaced with a placeholder; numerical values are unchanged.

No external funding or paid cloud accelerators were used in the reported pilot.
No institutional affiliation, grant rejection, peer review, or external validation
is claimed. The project was developed with AI coding/research assistance; model
training and inference were actually executed on the recorded device. This
report is a limited empirical software study and a proposal for further work.
Development-tool and AI-assistance service costs were not quantified; no zero-cost
project claim is made.
