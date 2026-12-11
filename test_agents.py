"""Tests for multi-agent-coder. All offline; the model is a MockClient."""

import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from agent import DEMO_SCRIPT
from llm import LLMError, MockClient
from planner import Orchestrator, plan_task
from rag import DocIndex
from tools import ToolError, build_tools, call_tool

REPO = os.path.dirname(os.path.abspath(__file__))


def test_plan_parses_valid_json():
    llm = MockClient(DEMO_SCRIPT)
    steps = plan_task("fix the login bug and add tests", llm)
    assert len(steps) == 3
    assert steps[0]["agent"] == "researcher"
    assert steps[0]["tool"] == "search_docs"


def test_plan_rejects_bad_json():
    llm = MockClient({"PLANNER:": "not json at all"})
    with pytest.raises(LLMError):
        plan_task("do a thing", llm)


def test_plan_rejects_step_missing_fields():
    llm = MockClient({"PLANNER:": '[{"agent": "coder"}]'})
    with pytest.raises(LLMError):
        plan_task("do a thing", llm)


def test_write_outside_workspace_refused(tmp_path):
    tools = build_tools(str(tmp_path))
    with pytest.raises(ToolError):
        call_tool(tools, "write_file",
                  {"path": "../escape.txt", "content": "x"})


def test_run_command_blocklist(tmp_path):
    tools = build_tools(str(tmp_path))
    with pytest.raises(ToolError):
        call_tool(tools, "run_command", {"command": "rm -rf /"})
    with pytest.raises(ToolError):
        call_tool(tools, "run_command", {"command": "sudo apt update"})


def test_query_db_select_only(tmp_path):
    tools = build_tools(str(tmp_path))
    con = sqlite3.connect(str(tmp_path / "app.db"))
    con.execute("CREATE TABLE t (a TEXT)")
    con.execute("INSERT INTO t VALUES ('hello')")
    con.commit()
    con.close()
    out = call_tool(tools, "query_db",
                    {"db": "app.db", "sql": "SELECT a FROM t"})
    assert "hello" in out
    with pytest.raises(ToolError):
        call_tool(tools, "query_db",
                  {"db": "app.db", "sql": "DELETE FROM t"})


def test_unknown_tool(tmp_path):
    tools = build_tools(str(tmp_path))
    with pytest.raises(ToolError):
        call_tool(tools, "nope", {})


def test_rag_finds_policy_line():
    index = DocIndex.build(os.path.join(REPO, "docs"))
    hits = index.search("how long are auth tokens valid?")
    assert hits
    assert hits[0]["file"] == "docs/Security/Policy.md"
    assert "30 min" in hits[0]["text"]


def test_orchestrator_mock_run(tmp_path):
    index = DocIndex.build(os.path.join(REPO, "docs"))
    tools = build_tools(REPO)
    trace = tmp_path / "trace.jsonl"
    orch = Orchestrator(MockClient(DEMO_SCRIPT), tools, index.search,
                        trace_path=str(trace))
    result = orch.run("fix the login bug and add tests")
    assert "30 min" in result["summary"]
    assert len(result["results"]) == 3
    lines = trace.read_text().splitlines()
    assert len(lines) == 5  # plan + 3 steps + summary
    assert json.loads(lines[0])["task"].startswith("fix the login")
