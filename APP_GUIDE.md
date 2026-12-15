# Storage-Native Intelligence

A working local research prototype for an 8 GB RAM machine. It runs a quantized
Qwen3-1.7B model on the CPU, searches local documents, can request a targeted
follow-up search or an arithmetic calculation, and shows its evidence and actions.

Implemented and tested on an 8 GB Apple M2 Mac on 2026-11-01. The Python application
uses only the standard library. Model inference uses a pinned llama.cpp release.

## Start here

On the original development machine the model and runtime are installed. For a fresh checkout run `python3 -m storage_ai setup` first. From Terminal:

```sh
cd /path/to/storage-native-intelligence
python3 -m storage_ai serve
```

Open **http://127.0.0.1:8765**. Keep the Terminal process running. Press Ctrl+C
there to stop both the application and its model process. On this Mac you can
also double-click `Start AI.command` in Finder.

The initial library contains the project architecture. Ask:

- “What is this project's memory budget?”
- “Calculate (145 * 27) + 18.”
- “Write a Python binary search function and explain its edge cases.”

Each question is independent in this version. It does not yet use conversation
history or learn new procedures from previous answers.

## Add your own knowledge

```sh
python3 -m storage_ai ingest /absolute/path/to/your/documents
python3 -m storage_ai search "your search terms"
python3 -m storage_ai ask "Your question" --research-steps 2
```

Accepted formats: UTF-8 `.txt`, `.md`, `.rst`, `.py`, `.js`, `.ts`, and `.sql`.
Ingestion skips hidden directories, symlinks, binary content and files over
10 MiB. Each file is imported independently; unchanged files are skipped and
changed files replace their old passages. Re-import after editing a source.
Deleted source files remain in the database until you remove them:

```sh
python3 -m storage_ai remove /absolute/path/to/your/documents/old-notes.md
```

`remove` accepts files and folders, also ones that no longer exist. It changes
only the library and never deletes files from disk.

PDF, DOCX and ZIM ingestion are not implemented yet.

The SQLite database lives in `data/knowledge.sqlite3`. Search uses FTS5 with
section-aware passages and BM25 ranking. It is lexical search: synonyms,
misspellings and language-specific morphology can cause missed results.

## Terminal use and comparisons

```sh
python3 -m storage_ai doctor
python3 -m storage_ai chat
python3 -m storage_ai ask "What is 19 multiplied by 23?" --json
python3 -m storage_ai ask "Your question" --model-only
python3 -m storage_ai ask "Your question" --research-steps 0
python3 -m storage_ai benchmark
python3 -m storage_ai evaluate
python3 -m unittest discover -s tests -v
```

`--research-steps 0` retains the initial retrieval but skips model-directed tool
selection. `--model-only` supplies neither document evidence nor calculator tools.
By default the controller permits at most two additional research actions and six
source passages; the CLI allows up to three actions. Inference has a 4,096-token
context, four CPU threads and one active request. Output is limited to 384 tokens
by default. Long answers can be cut off; the result includes a warning when that
happens. Large inputs are rejected when they exceed the context budget.

The calculator supports bounded real arithmetic and a small list of numeric
functions. It does not evaluate arbitrary Python. Model-generated code is shown
as text and is not executed. Symbolic algebra and isolated coding execution are
future tools.

## First measured results

See `reports/RESULTS.md`, `reports/baseline.json` and
`reports/evidence-evaluation.json` for measurements, full outputs and limitations.
The throughput benchmark uses three repetitions. The initial evidence evaluation
contains eight synthetic questions and deliberately fictional project facts.
It demonstrates access to supplied information, not broad reasoning improvement.
Those original app measurements used an unmodified model. Separate training studies are documented under `research/`.

The evaluation uses a separate `data/evaluation.sqlite3` fixture database, so its
fictional records do not enter your normal library. Expected-answer matching is
only a diagnostic; for example, matching an option name does not establish that
every statement about that option is correct.

## Installation on another machine

Use Python 3.12 or newer, copy this project, then run:

```sh
python3 -m storage_ai setup
python3 -m storage_ai ingest ARCHITECTURE.md
python3 -m storage_ai serve
```

Setup needs internet and approximately 1.2 GB of downloads. It pins and checks
SHA-256 hashes for the runtime archive and model before installation. Downloads
use temporary files; a failed download does not replace an existing model.
An interrupted download is restarted rather than resumed in this first version.

The lock file includes macOS arm64/x64 and Ubuntu arm64/x64 binaries. Only macOS
arm64 has been exercised here. Other Linux distributions may need a compatible
locally built llama.cpp. On platforms without a bundled asset, place
`llama-server` and `llama-bench` on PATH. Automatic Windows setup is not included.

Model: `unsloth/Qwen3-1.7B-GGUF`, Q4_K_M, 1,107,409,472 bytes. This is a community
quantization of Qwen's model, not a new model trained by this project. The
repository revision, model checksum and runtime hashes are in
`storage_ai/assets.lock.json`.

Upstream references:

- [Qwen base model](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Quantized model distribution](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF)
- [llama.cpp release b12028](https://github.com/ggml-org/llama.cpp/releases/tag/b12028)
- [llama-server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Offline behavior and current boundaries

Setup is the only application command that downloads files. Normal inference
uses a local GGUF file, llama.cpp offline mode and a loopback endpoint. The client
ignores HTTP proxy settings and rejects external endpoints and redirects.
The managed model server has an ephemeral API key, and the browser application
binds to localhost with session and origin checks. This is a single-user local
prototype; it is not designed to be exposed on a network.

Sources are evidence, not trusted instructions. The controller accepts only its
defined search/calculator actions. Model outputs can still contain unsupported
claims or fabricated citations. The application flags unknown source IDs and
missing document citations; it does not automatically prove citation support.
Inspect the retrieved passages when accuracy matters.

Cloud retrieval, live internet research, semantic indexes, large archives,
knowledge graphs, persistent learning and training are planned in
`ARCHITECTURE.md`; they are not connected in this version. Useful offline coverage
currently comes from the documents you import and the model's existing weights.

## Project layout

```text
storage_ai/       Python application, local browser interface and asset lock
eval/            Frozen synthetic evaluation specification
tests/           Deterministic controller, ingestion, calculator and HTTP tests
reports/         Benchmark records and a human-readable results note
data/            Local indexes and runtime logs (ignored by Git)
models/          Verified GGUF model (ignored by Git)
.runtime/        Verified llama.cpp binaries (ignored by Git)
```
