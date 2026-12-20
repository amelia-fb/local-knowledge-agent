"""Command line: `lka ingest <folder>`, `lka ask "question"`, `lka chat`, `lka status`."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agent import Agent, Answer
from .embeddings import Embedder, HashingEmbedder, OllamaEmbedder
from .llm import OllamaChat
from .ollama import OllamaError, OllamaHTTP
from .search import HybridSearcher
from .store import Store
from .tools import NoteTools

# below this best-match similarity the agent says "Not in your notes" without asking the LLM
DEFAULT_MIN_COSINE = {"ollama": 0.55, "hashing": 0.20}


def default_db() -> Path:
    return Path(os.environ.get("LKA_HOME", Path.home() / ".lka")) / "index.db"


def make_embedder(name: str) -> Embedder:
    if name.startswith("ollama"):
        model = name.split(":", 1)[1] if ":" in name else "nomic-embed-text"
        return OllamaEmbedder(model)
    return HashingEmbedder()


def confirm_on_terminal(path: str, content: str) -> bool:
    print(f"\nThe agent wants to save a note to {path}:\n" + "-" * 40 + f"\n{content}" + "-" * 40)
    try:
        return input("Save it? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def print_answer(ans: Answer, show_sources: bool):
    print(ans.text)
    if ans.abstained and ans.reason:
        print(f"  ({ans.reason})")
    if show_sources:
        print("\nRetrieved:")
        for ref in ans.retrieved:
            print(f"  - {ref}")
        print("Tools: " + ", ".join(name for name, _ in ans.tool_calls))


def build_agent(args) -> Agent:
    store = Store(args.db)
    if store.root is None:
        sys.exit("No notes indexed yet. Run: lka ingest <folder>")
    embedder = make_embedder(store.get_meta("embedder") or "hashing")
    kind = "ollama" if embedder.name.startswith("ollama") else "hashing"
    min_cos = args.min_cosine if args.min_cosine is not None else DEFAULT_MIN_COSINE[kind]
    confirm = (lambda p, c: True) if args.yes else confirm_on_terminal
    tools = NoteTools(store, HybridSearcher(store, embedder), embedder, confirm=confirm)
    return Agent(OllamaChat(args.model), tools, min_cosine=min_cos)


def cmd_ingest(args):
    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        sys.exit(f"Not a folder: {folder}")
    if args.embedder == "ollama" and not OllamaHTTP().available():
        print("Ollama is not running; using the offline hashing embedder. Start `ollama serve` for better search.")
        args.embedder = "hashing"
    embedder = make_embedder("ollama:" + args.embed_model if args.embedder == "ollama" else "hashing")
    store = Store(args.db)
    report = store.ingest(folder, embedder)
    files, chunks = store.counts()
    print(f"Indexed {folder.resolve()} with {embedder.name}: {report.summary()}.")
    print(f"Index now holds {files} files, {chunks} chunks ({args.db}).")


def cmd_ask(args):
    agent = build_agent(args)
    print_answer(agent.ask(args.question), args.sources)


def cmd_chat(args):
    agent = build_agent(args)
    print(f"Chatting with your notes in {agent.tools.root}. Empty line or Ctrl-D to quit.")
    history: list[dict] = []
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if not q:
            break
        ans = agent.ask(q, history=history[-6:])
        print_answer(ans, args.sources)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]


def cmd_status(args):
    store = Store(args.db)
    files, chunks = store.counts()
    print(f"index: {args.db}\nroot: {store.root}\nembedder: {store.get_meta('embedder')}\n"
          f"files: {files}, chunks: {chunks}\nollama running: {OllamaHTTP().available()}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lka", description="Ask your notes. Everything runs on this machine.")
    p.add_argument("--db", type=Path, default=default_db(), help="index file (default ~/.lka/index.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="index a folder of .md/.txt/.pdf notes")
    pi.add_argument("folder")
    pi.add_argument("--embedder", choices=["ollama", "hashing"], default="ollama")
    pi.add_argument("--embed-model", default="nomic-embed-text")
    pi.set_defaults(func=cmd_ingest)

    for name, fn, helptext in [("ask", cmd_ask, "ask one question"), ("chat", cmd_chat, "interactive chat")]:
        sp = sub.add_parser(name, help=helptext)
        if name == "ask":
            sp.add_argument("question")
        sp.add_argument("--model", default=os.environ.get("LKA_MODEL", "qwen2.5:3b"))
        sp.add_argument("--min-cosine", type=float, default=None)
        sp.add_argument("--sources", action="store_true", help="show retrieved passages and tool calls")
        sp.add_argument("--yes", action="store_true", help="save notes without asking")
        sp.set_defaults(func=fn)

    sub.add_parser("status", help="show what is indexed").set_defaults(func=cmd_status)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except OllamaError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
