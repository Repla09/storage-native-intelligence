# Positioning SNI against prior work

SNI is the name of this research software project and its resource-constrained
experimental program. It is not a claim that external-memory AI or separating
model parameters from stored evidence is a new invention.

| Prior work | Established direction | Relationship to this pilot |
|---|---|---|
| [kNN-LM — Khandelwal et al.](https://arxiv.org/abs/1911.00172) | Augment a pretrained language model with a non-parametric nearest-neighbor datastore. | External knowledge need not live entirely in model weights; this principle predates SNI. |
| [RAG — Lewis et al.](https://arxiv.org/abs/2005.11401) | Combine parametric generation with retrieved external evidence. | The local assistant is an implementation of this broad family, not an alternative invented here. |
| [RETRO — Borgeaud et al.](https://arxiv.org/abs/2112.04426) | Train a model with retrieved chunks and cross-attention; also investigate adapting pretrained transformers. | Retrieval-native training in Method III has substantial precedent. |
| [Memorizing Transformers — Wu et al.](https://arxiv.org/abs/2203.08913) | Attend to a non-differentiable memory of previous representations and use newly observed information at inference time. | Immediate use of external memories without changing weights is established prior work. |
| [Atlas — Izacard et al.](https://arxiv.org/abs/2208.03299) | Pretrain a retrieval-augmented model and study knowledge-intensive few-shot tasks and index changes. | Provides relevant comparisons for any future general language model claim. |
| [ReAct — Yao et al.](https://arxiv.org/abs/2210.03629) | Interleave language-model reasoning and tool actions. | Research-action selection is an established agent design. |
| [Toolformer — Schick et al.](https://arxiv.org/abs/2302.04761) | Train models to decide when and how to call external tools. | Method I specializes a small controller for a bounded version of this problem. |
| [MemGPT — Packer et al.](https://arxiv.org/abs/2310.08560) | Manage memory tiers and context through explicit control flow. | Relevant to future persistent memory and controller resource management. |
| [Titans — Behrouz et al.](https://arxiv.org/abs/2501.00663) | Introduce neural long-term memory mechanisms and memory architectures. | Learned neural memory is distinct from this pilot's explicit disk-backed records, but is relevant to broader memory claims. |
| [Engram — Cheng et al.](https://arxiv.org/abs/2601.07372) | Treat conditional memory lookup as a modeling primitive and study capacity/computation allocation and host-memory prefetching. | Particularly relevant 2026 precedent for the proposed native lookup mechanism; Method III must compare against this line of work rather than claim to originate it. |
| [Agent Distillation — Kang et al.](https://arxiv.org/abs/2505.17612) | Distill retrieval/code-tool behavior from larger agents into smaller models. | Closely related to Method I; our experiment is a small, local, structured-action study rather than a new distillation algorithm. |
| [QLoRA — Dettmers et al.](https://arxiv.org/abs/2305.14314) | Adapt quantized pretrained models using low-rank updates with memory-saving methods. | Our MLX training uses affine 4-bit weights and LoRA; it is not a reproduction of QLoRA's NF4 quantization. |

## What this repository contributes

- A local assistant, synthetic research-state generator, trained artifacts and
  reproducible measurement scripts that can be inspected on a consumer device.
- A controlled comparison of unmodified, adapted and smaller distilled research
  controllers, including strict output scoring, held-out wording and distractors.
- A from-scratch symbolic memory reader with no-evidence, corrupted-evidence,
  mutable-memory and deterministic lookup controls.
- A warm-cache disk-backed search/routing measurement and an explicit fallback
  stress test.
- A funding/compute-limited proposal whose results are not represented as measured.

These are engineering and pilot-study contributions. The present experiments do
not establish an algorithmic advance over the papers above, state-of-the-art
performance, broad research competence, or that storage can replace reasoning.
No exact-match search can establish that the project name or acronym has never
been used elsewhere; no such priority claim is made.
