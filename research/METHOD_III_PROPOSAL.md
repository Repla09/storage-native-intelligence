# Method III: a retrieval-native general backbone — unrun proposal

**Status: not implemented or trained at general-language scale. No performance
results exist for this method.** The pilot used a personal 8 GB Apple M2 and no
paid cloud accelerator budget. Lack of an allocated scaling budget is not
evidence that the proposed method works or that funding alone would make it work.

## Scientific question

Can training a compact backbone jointly with bounded external-memory access
improve grounded task completion per unit of memory, time and compute relative
to a matched dense model and an equally resourced post-hoc RAG system?

The hypothesis is not that all knowledge can be removed from weights. Language,
representations, algorithms and reasoning skills still require learned structure.
The goal is to make mutable, sourceable factual material available through
external storage, while preserving useful reasoning and communication abilities.

## Proposed implementation

1. Start with a compact decoder and explicit bounded retrieval interfaces. An
   optional sparse cross-attention module consumes retrieved records together
   with source/version identifiers. Compare this to plain retrieved-text input.
2. Train language modeling, evidence selection, source-grounded answering,
   tool-action choice and abstention together. Charge for retrieved bytes,
   generated tokens and lookup latency in a multi-objective evaluation; do not
   optimize a reward that can be maximized by always refusing to answer.
3. Mix relevant, irrelevant, stale and contradictory evidence. Update a held-out
   memory store without updating model weights and evaluate whether behavior
   follows the changed records appropriately.
4. Separate an untrusted document store from verified provenance and task state.
   Evaluate prompt injection and incorrect facts rather than assuming the memory
   is trustworthy.
5. Keep a genuinely usable local knowledge subset. Evaluate network loss,
   uncached queries, constrained bandwidth and cloud retrieval costs separately.

## Required comparisons

Use matched backbone sizes, training tokens, data quality and task budgets:

- Dense parametric model with no retrieval.
- Same backbone with post-hoc lexical/hybrid RAG.
- Retrieval-conditioned training with text-only evidence.
- Retrieval-native access module with all its index, retriever and encoder costs.
- Transparent lookup/tool baselines wherever the task permits them.

Ablate learned routing, memory size, evidence quality, retrieval budget, index
updates and the mechanism for combining evidence. Include natural-language
generalization and independently checked math/coding tasks. The symbolic reader
in Method II is not a substitute for these comparisons.

## Staged compute plan and funding request

First measure a short accelerator pilot before quoting any total training cost.
The pilot should establish tokens per second, peak training memory, retrieval
overhead and failure behavior for candidate model sizes. Use that measurement to
budget the full matched-baseline experiment and repeated seeds.

Useful support would include accelerator hours, storage/index build capacity,
independent evaluation effort and public artifact hosting. Support should fund
specified reproducible milestones, including negative results. No grant,
institutional affiliation, funding commitment, training duration or monetary cost
is claimed here.

The next acceptance gate is an improvement over matched baselines on held-out
end-to-end tasks after counting retrieval and tool overhead. A larger memory,
lower language-model perplexity or a favorable symbolic lookup result alone
would not satisfy that gate.

Related architectures and learning approaches are listed in
[RELATED_WORK.md](RELATED_WORK.md), especially RETRO, Atlas, kNN-LM, Toolformer
Agent Distillation, Memorizing Transformers and Engram.
