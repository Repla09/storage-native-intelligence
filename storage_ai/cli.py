"""Command line entry point. All commands except setup operate without cloud access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from .benchmark import benchmark, evaluate, system_info
from .research import ask
from .runtime import connection
from .setup import DEFAULT_MODEL, ROOT, find_binary, install
from .store import DEFAULT_DB, Store


def parser():
    app = argparse.ArgumentParser(description="Storage-Native Intelligence — local research assistant")
    sub = app.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="Download pinned, checksum-verified runtime and model (internet required)")
    sub.add_parser("doctor", help="Show local hardware, model, runtime and knowledge status")
    ingest = sub.add_parser("ingest", help="Index local UTF-8 text/documents/code")
    ingest.add_argument("paths", nargs="+")
    ingest.add_argument("--db", type=Path, default=DEFAULT_DB)
    remove = sub.add_parser("remove", help="Remove imported files or folders from the library, not from disk")
    remove.add_argument("paths", nargs="+")
    remove.add_argument("--db", type=Path, default=DEFAULT_DB)
    search = sub.add_parser("search", help="Search indexed passages without loading a model")
    search.add_argument("query")
    search.add_argument("--db", type=Path, default=DEFAULT_DB)
    search.add_argument("--limit", type=int, default=4)
    for name in ["ask", "chat", "serve", "benchmark", "evaluate"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        cmd.add_argument("--threads", type=int, default=4)
        if name in {"ask", "chat", "serve"}:
            cmd.add_argument("--endpoint", help="Use an already running loopback llama-server")
            cmd.add_argument("--db", type=Path, default=DEFAULT_DB)
            cmd.add_argument("--research-steps", type=int, choices=range(4), default=2)
            cmd.add_argument("--max-tokens", type=int, default=384)
        if name == "ask":
            cmd.add_argument("question")
            cmd.add_argument("--model-only", action="store_true")
            cmd.add_argument("--json", action="store_true")
        if name == "serve":
            cmd.add_argument("--port", type=int, default=8765)
        if name in {"benchmark", "evaluate"}:
            default = "baseline.json" if name == "benchmark" else "evidence-evaluation.json"
            cmd.add_argument("--output", type=Path, default=ROOT / "reports" / default)
        if name == "evaluate":
            cmd.add_argument("--suite", type=Path, default=ROOT / "eval" / "smoke.json")
    return app


def display(result):
    print("\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(f"  [{source['citation']}] {source['title']} — {source['source']}")
    for warning in result["citation_warnings"]:
        print(f"Note: {warning}")
    print(f"\n{result['elapsed_seconds']:.2f}s · {len(result['trace'])} tool actions")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "setup":
            install()
        elif args.command == "doctor":
            info = system_info()
            info.update({"free_disk_bytes": shutil.disk_usage(ROOT).free,
                         "model_present": DEFAULT_MODEL.is_file(),
                         "model_path": str(DEFAULT_MODEL)})
            try:
                info["runtime_path"] = str(find_binary("llama-server"))
            except FileNotFoundError:
                info["runtime_path"] = None
            with Store() as store:
                info["knowledge"] = store.stats()
            print(json.dumps(info, indent=2))
        elif args.command == "ingest":
            with Store(args.db) as store:
                print(json.dumps({"files": store.ingest(args.paths), **store.stats()}, indent=2))
        elif args.command == "remove":
            with Store(args.db) as store:
                print(json.dumps({"removed": store.remove(args.paths), **store.stats()}, indent=2))
        elif args.command == "search":
            with Store(args.db) as store:
                print(json.dumps([p.to_dict() for p in store.search(args.query, args.limit)],
                                 indent=2, ensure_ascii=False))
        elif args.command in {"benchmark", "evaluate"}:
            common = {"model": args.model, "threads": args.threads, "output": args.output}
            result = benchmark(**common) if args.command == "benchmark" else evaluate(**common, suite=args.suite)
            print(f"Report: {args.output}")
            if "summary" in result:
                print(json.dumps(result["summary"], indent=2))
        else:
            if not args.endpoint:
                print("Loading local CPU model…", file=sys.stderr)
            with connection(args.endpoint, args.model, args.threads) as (client, _):
                if args.command == "serve":
                    from .web import serve
                    serve(client, args.db, args.port, args.research_steps, args.max_tokens)
                elif args.command == "ask":
                    with Store(args.db) as store:
                        result = ask(client, store, args.question, retrieve=not args.model_only,
                                     steps=args.research_steps, max_tokens=args.max_tokens)
                    print(json.dumps(result, indent=2, ensure_ascii=False)) if args.json else display(result)
                else:
                    print("Ready. Each question is researched independently. /quit to exit.")
                    with Store(args.db) as store:
                        while True:
                            try:
                                question = input("\nYou: ").strip()
                            except EOFError:
                                break
                            if question in {"/quit", "/exit"}:
                                break
                            if question:
                                display(ask(client, store, question, steps=args.research_steps,
                                            max_tokens=args.max_tokens))
        return 0
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
