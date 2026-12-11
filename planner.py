"""Planner agent, worker agents and the orchestrator.

The planner asks the model for a JSON plan: ordered steps, each naming the
agent, the tool and its input. Workers carry out one step each through the
tool registry. The orchestrator runs the steps in order, records every step
in a JSONL trace, and asks the model to summarise the run.
"""

import json

from llm import LLMError
from tools import call_tool

PLANNER_SYSTEM = (
    "You are the planner agent of a coding assistant. Break the user's task "
    "into small ordered steps. Reply with JSON only: a list of steps, each "
    "with keys agent (researcher, coder or tester), tool (a tool name) and "
    "input (an object of tool arguments). Use search_docs for questions "
    "about company rules, read_file before changing code, and run_command "
    "to run tests."
)

SUMMARY_SYSTEM = (
    "You are the coding assistant. Summarise the completed run for the user: "
    "what was found, what was done, what is still open. Be concrete."
)


def plan_task(task, llm):
    reply = llm.complete([
        {"role": "system", "content": "PLANNER: " + PLANNER_SYSTEM},
        {"role": "user", "content": "PLANNER: " + task},
    ])
    try:
        steps = json.loads(reply)
    except json.JSONDecodeError:
        raise LLMError("planner did not return valid JSON: %s" % reply[:200])
    if not isinstance(steps, list) or not steps:
        raise LLMError("planner returned an empty or invalid plan")
    for step in steps:
        if not all(k in step for k in ("agent", "tool", "input")):
            raise LLMError("planner step is missing agent/tool/input: %s" % step)
    return steps


class Orchestrator:
    def __init__(self, llm, tools, search_docs, trace_path=None):
        self.llm = llm
        self.tools = tools
        self.search_docs = search_docs  # callable(query, top_k) -> list
        self.trace_path = trace_path

    def _log(self, record):
        if self.trace_path:
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def run_step(self, step):
        agent, tool_name = step["agent"], step["tool"]
        if tool_name == "search_docs":
            hits = self.search_docs(step["input"].get("query", ""), top_k=3)
            result = "\n---\n".join(
                "%s:%s\n%s" % (h["file"], h["lines"], h["text"]) for h in hits
            ) or "no matching docs found"
        else:
            result = call_tool(self.tools, tool_name, step["input"])
        record = {"agent": agent, "tool": tool_name,
                  "input": step["input"], "result": result[:2000]}
        self._log(record)
        return record

    def run(self, task):
        steps = plan_task(task, self.llm)
        self._log({"task": task, "plan": steps})
        results = [self.run_step(s) for s in steps]
        summary = self.llm.complete([
            {"role": "system", "content": "SUMMARY: " + SUMMARY_SYSTEM},
            {"role": "user", "content": "SUMMARY: task=%s\nsteps=%s" % (
                task, json.dumps(results))},
        ])
        self._log({"summary": summary})
        return {"task": task, "steps": steps, "results": results,
                "summary": summary}
