# Initial prototype results — 2026-11-01

This file records the initial unmodified-model prototype. The later training
study is documented in [the research report](../research/PAPER.md).

The prototype runs locally on this 8 GB Apple M2 Mac using CPU inference. No
model weights were trained or updated. The current model is Qwen3-1.7B Q4_K_M,
with a 1,107,409,472-byte GGUF file, running through llama.cpp b12028.

## Inference baseline

| Measurement | Observed result |
|---|---:|
| Prompt processing, 128 tokens | 145.5 tokens/second |
| Generation, 32 tokens | 47.4 tokens/second |
| Server startup to healthy | 2.92 seconds |
| Sampled server RSS peak | 2,180 MiB (2.13 GiB) |
| CPU threads | 4 |
| Context capacity | 4,096 tokens |
| GPU offload | Disabled; device set to `none` |

Throughput is the llama-bench average across three repetitions. Startup is a
warm-cache observation; filesystem caches were not flushed. RSS was sampled
approximately every 250 ms during separate server/task measurements. It excludes
other applications and is not an exact peak or whole-system memory measurement.
The model file size is smaller than the running model's memory footprint.

The baseline task responses took approximately 1.0–3.6 seconds with small prompts.
One math answer gave the correct value, then continued repeating its conclusion
until it reached the 160-token limit. This shows why output discipline needs its
own evaluation. Document research can take longer: an interactive project-budget
question with a planning call took about 17 seconds in a separate diagnostic.

The baseline was collected before adding explicit prompt-budget validation to
the Python client. The model/backend settings are unchanged; rerunning the
command measures the current client including its template/tokenization requests.

Raw measurements, commands, model checksum and full task responses:
[baseline.json](baseline.json). Sanitized runtime logs: [baseline.server.txt](baseline.server.txt)
and [baseline.llama-bench.txt](baseline.llama-bench.txt).

## Controlled evidence diagnostic

Eight frozen synthetic questions were run in two modes. Both modes used the
same model, deterministic decoding, answer instructions and 160-token output
limit. Retrieval used SQLite FTS5, without extra planning or calculator calls,
to isolate the effect of supplied document evidence.

| Category | Model alone: target answer matched | With retrieval: target answer matched |
|---|---:|---:|
| General research, including one unavailable fact | 1 / 4 | 4 / 4 |
| Mathematics | 2 / 2 | 2 / 2 |
| Coding documentation | 0 / 2 | 2 / 2 |
| Total | 3 / 8 | 8 / 8 |

Mean end-to-end answer time was 1.91 seconds without retrieval and 2.91 seconds
with retrieval. The model alone appropriately declined to invent the fictional
document facts. Retrieval gave it access to those facts. The arithmetic questions
were already answerable without the documents; this experiment does not show a
gain in mathematical reasoning or programming ability.

No unknown citation IDs occurred in this evaluation. Two retrieval answers had
no document citation and were flagged: an arithmetic answer with irrelevant
retrieved material, and one coding-documentation answer. Whether each cited
passage actually supports each claim has not been automatically established.

These are simple expected-text checks on a tiny synthetic suite. The missing-fact
check accepts broad abstention wording; the retry-option check matches the option
name without verifying every part of the answer. The suite does not establish
broad factual accuracy, multi-step reasoning, robust abstention or coding quality.

Specification: [../eval/smoke.json](../eval/smoke.json).
All answers and timing records: [evidence-evaluation.json](evidence-evaluation.json).

## Integration and automated checks

- Fourteen deterministic automated checks pass. They cover changing/unchanged
  document imports, stale-index removal, section metadata, Unicode token search,
  bounded calculations, forbidden actions, citation-ID checking, prompt-budget
  rejection, checksum failure and browser origin/session boundaries.
- A real-model test retrieved a synthetic fact and cited its supplied source.
- The browser interface calculated `(145 * 27) + 18 = 3933` and displayed the
  calculator action. See [prototype.png](prototype.png).
- A real document query recovered the project memory-allocation table from the
  architecture file. Initial retrieval ranking was weak; section-aware chunking
  and heading metadata improved access to that table.

## Next engineering milestone

Expand the held-out evaluation with multi-document research, contradictory and
irrelevant sources, independent coding checks, and more difficult math. Measure
query selection and stopping decisions separately. Add a cloud retrieval backend
with an explicit offline fallback after these local behaviors are reliable.
Model adaptation should target the failures found by those evaluations.
