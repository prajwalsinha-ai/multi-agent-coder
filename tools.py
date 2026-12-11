"""MCP-style tools.

Each tool has a name, a description and a JSON input schema, exactly like an
MCP tool definition, plus a local handler. Agents only ever call tools
through this registry, never raw OS calls. File tools are sandboxed to one
workspace directory, commands run through a blocklist, and the database tool
only allows SELECT queries.
"""

import json
import os
import re
import sqlite3
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass

MAX_OUTPUT_CHARS = 20000

BLOCKED_COMMANDS = [
    r"\brm\s+-rf\b", r"\bsudo\b", r"\bmkfs\b", r"\bdd\b", r"\bshutdown\b",
    r"\breboot\b", r":\(\)\s*\{", r"\|\s*sh\b", r"\|\s*bash\b",
    r">\s*/dev/", r"\bchmod\s+777\b", r"\bchown\b",
]


class ToolError(Exception):
    """Raised when a tool call is refused or fails."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: object  # callable(dict) -> str


class Workspace:
    """One directory the agents are allowed to touch."""

    def __init__(self, root):
        self.root = os.path.abspath(root)

    def resolve(self, path):
        full = os.path.abspath(os.path.join(self.root, path))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise ToolError("path escapes the workspace: %s" % path)
        return full


def _is_blocked(command):
    return any(re.search(p, command) for p in BLOCKED_COMMANDS)


def build_tools(workspace_root):
    ws = Workspace(workspace_root)

    def read_file(args):
        path = ws.resolve(args["path"])
        with open(path, encoding="utf-8") as f:
            return f.read(MAX_OUTPUT_CHARS)

    def write_file(args):
        path = ws.resolve(args["path"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(args["content"])
        return "wrote %s (%d chars)" % (args["path"], len(args["content"]))

    def list_files(args):
        path = ws.resolve(args.get("dir", "."))
        return "\n".join(sorted(os.listdir(path)))

    def run_command(args):
        cmd = args["command"]
        if _is_blocked(cmd):
            raise ToolError("command refused by safety blocklist: %s" % cmd)
        try:
            proc = subprocess.run(
                cmd, shell=True, cwd=ws.root, capture_output=True,
                text=True, timeout=30,
            )
        except subprocess.TimeoutExpired:
            raise ToolError("command timed out after 30s: %s" % cmd)
        out = (proc.stdout + proc.stderr)[:MAX_OUTPUT_CHARS]
        return "exit %d\n%s" % (proc.returncode, out)

    def query_db(args):
        sql = args["sql"].strip()
        if not re.match(r"(?i)^(SELECT|WITH)\b", sql):
            raise ToolError("only SELECT queries are allowed")
        path = ws.resolve(args["db"])
        con = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
        try:
            rows = con.execute(sql).fetchall()
        finally:
            con.close()
        return json.dumps(rows, default=str)[:MAX_OUTPUT_CHARS]

    def fetch_url(args):
        req = urllib.request.Request(
            args["url"], headers={"User-Agent": "multi-agent-coder/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                if "text" not in resp.headers.get("Content-Type", "text"):
                    raise ToolError("URL did not return text")
                return resp.read(1_000_000).decode("utf-8", "replace")[:MAX_OUTPUT_CHARS]
        except urllib.error.URLError as e:
            raise ToolError("could not fetch URL: %s" % e.reason)

    def github_issue(args):
        url = "https://api.github.com/repos/%s/%s/issues/%s" % (
            args["owner"], args["repo"], args["number"])
        req = urllib.request.Request(
            url, headers={"User-Agent": "multi-agent-coder/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.load(resp)
        except urllib.error.URLError as e:
            raise ToolError("could not reach GitHub API: %s" % e.reason)
        return "Issue #%s: %s\nState: %s\n%s" % (
            data.get("number"), data.get("title"), data.get("state"),
            (data.get("body") or "")[:2000])

    def tool(name, description, schema, handler):
        return Tool(name, description, schema, handler)

    return {
        "read_file": tool(
            "read_file", "Read a file inside the workspace.",
            {"type": "object", "properties": {"path": {"type": "string"}},
             "required": ["path"]}, read_file),
        "write_file": tool(
            "write_file", "Write a file inside the workspace.",
            {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}},
             "required": ["path", "content"]}, write_file),
        "list_files": tool(
            "list_files", "List files in a workspace directory.",
            {"type": "object", "properties": {"dir": {"type": "string"}}},
            list_files),
        "run_command": tool(
            "run_command",
            "Run a shell command in the workspace (destructive commands are blocked).",
            {"type": "object", "properties": {"command": {"type": "string"}},
             "required": ["command"]}, run_command),
        "query_db": tool(
            "query_db",
            "Run a read-only SELECT query on a SQLite database in the workspace.",
            {"type": "object", "properties": {
                "db": {"type": "string"}, "sql": {"type": "string"}},
             "required": ["db", "sql"]}, query_db),
        "fetch_url": tool(
            "fetch_url", "Fetch a web page as text.",
            {"type": "object", "properties": {"url": {"type": "string"}},
             "required": ["url"]}, fetch_url),
        "github_issue": tool(
            "github_issue", "Read a public GitHub issue (no login needed).",
            {"type": "object", "properties": {
                "owner": {"type": "string"}, "repo": {"type": "string"},
                "number": {"type": "integer"}},
             "required": ["owner", "repo", "number"]}, github_issue),
    }


def call_tool(tools, name, args):
    """Call one tool by name with already-parsed args. Returns text."""
    if name not in tools:
        raise ToolError("unknown tool: %s" % name)
    try:
        return tools[name].handler(args)
    except ToolError:
        raise
    except (OSError, ValueError, KeyError) as e:
        raise ToolError("%s failed: %s" % (name, e))
