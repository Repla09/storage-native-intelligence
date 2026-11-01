# Storage-Native Intelligence: proposed first architecture

Prepared 2026-10-31 from the project notes and the proposed cloud/offline extension.
Updated 2026-11-01: a CPU-only local prototype, document retrieval, bounded
research tools and an initial benchmark/evaluation are implemented. See README.md
and reports/ for initial measurements. Separate adaptation/distillation and
from-scratch symbolic-reader experiments were subsequently completed; see
research/PAPER.md for measured results, failed hypotheses and limitations.

## Objective and limits

Build an assistant that runs on an 8 GB RAM, CPU-only device, answers from local
evidence, and can extend its knowledge through a cloud retrieval service when
connected. Keep model, tokenizer, inference runtime, search index and a useful
core corpus available offline. Network access expands coverage and freshness.

Confirmed user direction: a general-purpose assistant that researches available
data intelligently, with additional emphasis on mathematics and coding. Keep
general research as a first-class capability throughout model selection and
training; math and coding are priority evaluation areas, not domain restrictions.

External storage expands accessible information. It does not automatically expand
reasoning ability or replace model working memory. Knowledge and reasoning are
also not completely separable in model weights. Treat improved reasoning from
retrieval and tools as a hypothesis to measure.

## Research behavior and priority capabilities

The proposed research loop is: understand the question, identify missing
information, search, inspect original evidence, identify remaining gaps, perform
a targeted follow-up or verification, and answer with traceable support. For a
simple question, skip unnecessary planning and follow-up calls.

Maintain a compact evidence ledger containing subquestions, candidate claims,
source identifiers, supporting passages, contradictions and unresolved gaps.
Choose follow-up queries from those gaps rather than repeatedly paraphrasing
the original question. Follow document references and broaden the subject search
when the first results are inadequate. Treat retrieved text as evidence rather
than instructions to the controller.

The controller enforces hard search, token, time and memory limits. Stop when
the requested claims have adequate support, when a follow-up adds no useful
evidence, or when the budget is exhausted. Report unresolved gaps rather than
interpreting exhausted search as proof that an answer does not exist. Whether
these policies improve answer quality is an explicit evaluation question.

Priority tool paths:

- General research: compare sources, preserve publication/retrieval dates,
  distinguish evidence from inference, and handle conflicting accounts.
- Mathematics: translate the problem into explicit assumptions and use bounded
  numerical or symbolic tools to check calculations, units, domains and edge
  cases. Numerical spot checks do not establish a mathematical proof; retain
  that distinction in answers and evaluation.
- Coding: retrieve documentation matching the relevant language/library version,
  inspect code, propose a solution, and run bounded tests in an isolated execution
  environment. Include tests independent of the generated solution; passing its
  own examples alone does not establish correctness.

Use a common controller and model initially. Add specialist adapters or models
only after measuring a benefit that justifies loading time and memory overhead.
Code execution must have enforced resource and filesystem/network boundaries;
a subprocess timeout alone is not an isolation boundary.

## Request flow

1. A local controller receives the question and enforces time, memory and tool budgets.
2. Search local documents, installed knowledge packs and verified memory.
3. If online mode is enabled and evidence is missing or freshness matters, query
   the remote knowledge service. Live web search is a separate optional tool.
4. Merge results, remove duplicates, preserve conflicting evidence and select
   a small set of passages that fits the model context budget.
5. The local model answers with source references, or requests a bounded follow-up
   search/calculation. Start with at most two follow-up searches.
6. Validate source identifiers and calculation results. Citation presence alone
   does not establish that the source supports the claim.
7. Cache eligible passages, including source version and retrieval date. Store
   proposed memories separately from verified memories.

No cloud inference is required for this design. A stronger remote model can be
added as an optional, separately evaluated mode later.

## Components

| Component | First implementation | Later experiment |
|---|---|---|
| Inference | llama.cpp, one quantized model, bounded context | Compare models, quantizations and context sizes |
| Controller | Small Python application with explicit state transitions | Learned query selection and stopping policy |
| Local catalog | SQLite metadata and source/chunk identifiers | Subject routing with a global-search fallback |
| Local search | SQLite FTS5 | Hybrid semantic search on selected shards |
| Original content | Local documents or archive-backed source resolver | ZIM collections and versioned knowledge packs |
| Cloud library | Object storage plus a search API near its indexes | Incremental pack downloads and regional mirrors |
| Working memory | Bounded evidence and task state | Evidence compression with references to originals |
| Persistent memory | SQLite records with provenance and verification state | Reusable, tested task procedures |
| Relationships | Document/source links | Extracted graph edges only where evaluations justify them |

An object-storage bucket alone is not a search engine. Query the server-side
index and fetch selected passages; avoid opening a remote SQLite database over
a network-mounted drive. Large archives can remain in object storage while
search shards run on a server near that storage.

SQLite FTS5 supports external-content tables to avoid storing a second copy of
text inside FTS. Its content table must remain consistent with the index. A ZIM
archive needs an explicit resolver/ingestion design; an external-content table
does not automatically search arbitrary archive files. See the
[SQLite FTS5 documentation](https://www.sqlite.org/fts5.html).

## Connectivity and offline behavior

| Mode | Evidence available | Behavior |
|---|---|---|
| Offline | Core packs, personal documents, downloaded packs, cache and local memory | No external requests; state when necessary evidence is unavailable |
| Online | Local evidence plus remote library; optional live web results | Search remote sources only when useful; cache permitted results |
| Connection lost | Local evidence plus successfully completed downloads | Cancel remote work at its deadline and finish locally |

Use request deadlines and a circuit breaker after repeated remote failures.
Partial downloads go to temporary files and become visible only after checksum
verification and an atomic commit. Manifests carry pack version, source dates,
licensing information and hashes. Pin core packs and user-selected material;
evict only disposable cache entries under a configurable disk quota.

Offline coverage depends on what was actually downloaded. Cloud-only facts are
not available offline. Cached summaries are useful navigation aids, but keep the
supporting passages when an offline answer needs evidence. Private documents and
conversation memory stay local by default; remote query generation should avoid
copying private content into cloud search requests.

## Memory and storage budget

Initial planning allocation, not measured usage:

| Allocation | Target ceiling |
|---|---:|
| Operating system and other services | 2.0 GiB |
| Model, KV cache and inference buffers combined | 3.0 GiB |
| Active retrieval/index cache | 0.75 GiB |
| Controller and task state | 0.25 GiB |
| Unallocated headroom | 2.0 GiB |

An advertised 8 GB machine may expose a different usable memory amount; reduce
these budgets to match the actual device. Begin at a 4,096-token context with
one active request. Measure resident memory, available system RAM, swap/page
fault behavior and end-to-end latency. Memory mapping is an I/O mechanism, not
a guarantee that a large index has a small resident working set.

At 10 million passages, 384-dimensional float32 vectors alone consume 15.36 GB
in decimal units, before text, graph edges or index overhead. Do not load a
whole-corpus vector index into RAM. Start with lexical search and bounded shards;
evaluate a disk-oriented vector system only when semantic-search gains justify
its complexity. [DiskANN](https://github.com/microsoft/DiskANN) is a candidate
to investigate, not an already selected or benchmarked dependency.

Build large indexes on a more capable machine where practical and distribute
immutable packs. Index construction and inference have different memory needs.
Avoid committing hundreds of gigabytes to graphs or embeddings before measuring
their value. Schedule embedding/reranking so peak concurrent memory stays within
budget; unloading the main model on every query may introduce unacceptable delay.

## Model strategy

Retain Qwen3-1.7B as the reproducible baseline from the original proposal. Also
evaluate small alternatives, including Qwen3.5-0.8B and Qwen3.5-2B, subject to
runtime compatibility and target-device measurements. Their official model
cards list Apache-2.0 licensing; this does not establish that they are the best
models for this workload:

- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)

Compare practical 4-bit configurations at matched context/output limits and
record model checksum, quantization, runtime revision, CPU, thread count and
execution backend. Test text-only inference first.

## Training strategy

Define efficiency as correct, grounded task completions per second, per unit
of peak RAM and, where measurable, per joule. Raw tokens per second is not enough:
an agent generating many unnecessary tokens can appear fast while solving slowly.

1. Establish an unmodified-model baseline before training.
2. Collect verified examples of search-query construction, evidence selection,
   structured tool calls, calculation, contradiction handling and abstention.
3. Use a capable teacher to generate candidate tool trajectories where permitted,
   then validate outcomes and remove low-quality demonstrations.
4. Fine-tune an existing small model with LoRA/QLoRA on suitable training hardware.
   Train on useful behavior rather than trying to memorize the entire library.
5. Evaluate on held-out documents and task families, then merge adapters where
   supported, quantize and repeat the target-device evaluation.

LoRA makes adaptation cheaper; it does not inherently make inference faster.
Distillation may let a smaller model meet the same task-quality target, but that
must be demonstrated. Quantization can reduce memory while degrading accuracy.
Keep training compute separate from the 8 GB CPU deployment requirement.

[QLoRA](https://arxiv.org/abs/2305.14314) supports memory-efficient adaptation.
[Agent Distillation](https://arxiv.org/abs/2505.17612) reports promising small-model
retrieval/code-tool results on its evaluated tasks. Neither proves superiority
for this project. Broadly surpassing Qwen through training from scratch is a
much larger research and compute program than this initial prototype.

Updating external memory does not update model weights. New model versions
must be trained, tested and released explicitly; generated answers must not
silently become trusted training data.

## First experiments and build order

Phase 1: local inference and measurement.

- Run a baseline model through llama.cpp and expose a minimal local chat client.
- Measure cold startup, first-token latency, prompt processing, generation speed,
  peak RAM and long-response behavior on the actual minimum-spec machine.
- Use [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)
  for inference measurements and a separate end-to-end task runner.

Phase 2: controlled evidence experiment.

- Begin with a small, fixed document collection and about 100 manually checked
  questions: direct facts, multi-document questions, calculations, contradictions
  and questions whose answers are absent.
- Proposed initial split: 40 general research tasks, 30 mathematics tasks and
  30 coding tasks. Distribute missing-evidence and misleading-evidence cases
  across these groups. This is an initial diagnostic set, not sufficient evidence
  of broad general capability.
- Compare model alone, model with manually selected correct passages, and model
  with automatically retrieved passages. The manually selected evidence isolates
  model limitations from retrieval failures.
- Record answer accuracy, citation support, retrieval recall, unsupported claims,
  abstention, total latency and peak memory. Freeze the test set before tuning.
- Report results separately for general research, math and coding. Preserve a
  general-research regression set during specialization; reject improvements
  that merely hide a substantial loss of general capability in an average score.
  For coding, use held-out execution tests; for math, use checked answers and
  explicit reasoning/proof criteria where appropriate.

Phase 3: online extension and disconnection test.

- Add a second corpus available only through the remote retrieval API.
- Verify that remote passages can be cited and cached, then disable networking.
- Verify continued operation on local/cached material and explicit limitations
  for uncached material. Test service failure and partial-download recovery.

Phase 4: specialization and scale.

- Compare the unmodified and adapted models with the same corpus, tools, context,
  hardware and task limits. Report training cost separately from inference cost.
- Increase corpus size, then add semantic retrieval, hierarchical routing,
  memory or graph traversal one component at a time. Remove components that add
  cost without measurable benefit. Keep a fallback search path when subject
  routing picks the wrong category.

The initial success criterion is a demonstrated improvement in grounded answers
over the same model alone while remaining usable within the device's memory and
latency budget. It is not a claim of frontier-level general reasoning.
