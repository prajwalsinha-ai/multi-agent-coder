"""Command line for multi-agent-coder: a mini Claude Code.

Usage:
  python agent.py plan "fix the login bug and add tests"
  python agent.py run "fix the login bug and add tests" [--mock] [--workspace DIR] [--docs DIR]
  python agent.py ask "how long are auth tokens valid?"
  python agent.py tools
  python agent.py index [--docs DIR]

Real runs need an LLM key: export LLM_API_KEY, and optionally
LLM_BASE_URL / LLM_MODEL for any OpenAI-compatible API. --mock runs the
whole loop with a scripted demo model, no key needed.
"""

import argparse
import json
import os
import sys

from llm import LLMError, MockClient, client_from_env
from planner import Orchestrator, plan_task
from rag import DocIndex
from tools import build_tools

DEMO_SCRIPT = {
    "PLANNER:": json.dumps([
        {"agent": "researcher", "tool": "search_docs",
         "input": {"query": "auth token expiry"}},
        {"agent": "coder", "tool": "read_file",
         "input": {"path": "demo/app.py"}},
        {"agent": "tester", "tool": "run_command",
         "input": {"command": "python3 -m pytest demo -q"}},
    ]),
    "SUMMARY:": (
        "Found the bug: docs/Security/Policy.md says auth tokens expire in "
        "30 min, but demo/app.py allows 300 min. The test run confirms it: "
        "test_token_expiry fails. Fix: change 300 to 30 in demo/app.py and "
        "re-run the tests."
    ),
}


def _load_index(docs_dir):
    index_file = os.path.join(docs_dir, ".index.json")
    if os.path.exists(index_file):
        return DocIndex.load(index_file)
    return DocIndex.build(docs_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="multi-agent-coder: a mini Claude Code")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("task")
    p.add_argument("--mock", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--mock", action="store_true")
    r.add_argument("--workspace", default=".")
    r.add_argument("--docs", default="docs")
    r.add_argument("--trace", default="runs/trace.jsonl")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--docs", default="docs")
    sub.add_parser("tools")
    i = sub.add_parser("index")
    i.add_argument("--docs", default="docs")
    args = parser.parse_args(argv)

    if args.command == "tools":
        for name, tool in sorted(build_tools(".").items()):
            print("%s: %s" % (name, tool.description))
        return 0

    if args.command == "index":
        index = DocIndex.build(args.docs)
        index.save(os.path.join(args.docs, ".index.json"))
        print("indexed %d chunks from %s" % (len(index.chunks), args.docs))
        return 0

    if args.command == "ask":
        index = _load_index(args.docs)
        for hit in index.search(args.question):
            print("%s:%s (score %s)\n%s\n" % (
                hit["file"], hit["lines"], hit["score"], hit["text"]))
        return 0

    llm = MockClient(DEMO_SCRIPT) if args.mock else client_from_env()
    if args.command == "plan":
        steps = plan_task(args.task, llm)
        print(json.dumps(steps, indent=2))
        return 0

    # run
    tools = build_tools(args.workspace)
    index = _load_index(args.docs)
    os.makedirs(os.path.dirname(args.trace) or ".", exist_ok=True)
    orch = Orchestrator(llm, tools, index.search, trace_path=args.trace)
    try:
        result = orch.run(args.task)
    except LLMError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    print(result["summary"])
    print("\ntrace: %s" % args.trace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
