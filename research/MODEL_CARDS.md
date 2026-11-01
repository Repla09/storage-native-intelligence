# Trained artifact cards

## Adapted research-action controllers

- Teacher bases: `mlx-community/Qwen3-1.7B-4bit`, derived from `Qwen/Qwen3-1.7B`.
- Student bases: `mlx-community/Qwen3-0.6B-4bit`, derived from `Qwen/Qwen3-0.6B`.
- Licenses: Apache-2.0; see the root LICENSE/NOTICE and upstream model cards.
- Conversion/model revisions and original hashes: [models.lock.json](models.lock.json).
- Adaptation: rank-8 LoRA on the last four blocks of affine 4-bit pretrained
  models; fixed training seeds 11, 22, 33. This is not pretraining from scratch.
- Input: a natural-language question plus explicitly formatted evidence state.
- Output: one JSON action and argument, under the protocol's narrow contract.
- Training data: synthetic generated research states. Students use only verified
  outputs from the corresponding adapted teacher. No user documents are used.
- Intended use: inspecting local adaptation/distillation and bounded tool-policy
  experiments. Broad research competence and natural coding/math quality have
  not been established by these tests.
- Known evaluation issues: fixed source-ID conventions, limited task families,
  strict formatting, only three local training seeds and one device. Consult
  the source-ID diagnostic and paper before interpreting apparent improvements.

The adapters are not standalone models. The base weights must be downloaded
separately. The repository includes final adapters, configurations, training
records and hashes; it does not redistribute full pretrained bases.

## From-scratch symbolic memory readers

- Architecture: two width-96 Transformer encoder blocks, four attention heads,
  a learned symbolic embedding/position representation and a 64-class answer head.
- Initialization: random; no pretrained model is used.
- Training data: fresh random entity/relation/value records at every batch.
- Task: read a query and a small retrieved symbolic memory, then classify the
  requested value. Indexed and full-record contexts are mixed during training.
- Evaluation memory: SQLite-persisted test worlds; exact-key queries are supplied
  by the benchmark. The reader does not learn database addressing or retrieval.
- Intended use: a controlled memory-reading ablation, not a conversational or
  general language model. It cannot accept ordinary text questions directly.
- Controls: full context, irrelevant evidence, no evidence, a changed stored value,
  and a deterministic SQL lookup with no neural reader.

No artifact in this repository is the proposed large-scale "Pure SNI" backbone.
That third method remains a research proposal with no trained checkpoint or score.
