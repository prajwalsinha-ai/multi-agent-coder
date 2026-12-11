# multi-agent-coder

A mini Claude Code: give it a coding task in plain English and a team of agents does it. A **planner agent** breaks the task into steps, then **worker agents** carry them out: a researcher searches your internal docs, a coder reads and writes files, a tester runs commands. Workers only touch the world through **MCP-style tools** (GitHub, terminal, browser, database), and every step is written to a trace file you can read.

Built after the multi-agent project in Yudi J's reel with Harika Satti (ML Engineer, Amazon): a planner agent, MCP tools, and internal RAG over company docs.

## How it works

```
you: "fix the login bug and add tests"
        |
  planner agent  ->  [ {researcher, search_docs, "auth token expiry"},
                       {coder, read_file, "demo/app.py"},
                       {tester, run_command, "pytest demo"} ]
        |
  researcher  ->  docs/Security/Policy.md:4 "Auth tokens expire in 30 min."
  coder       ->  reads demo/app.py, finds tokens allowed for 300 min
  tester      ->  runs pytest, test_token_expiry fails, bug confirmed
        |
  summary + trace in runs/trace.jsonl
```

- **Planner** (`planner.py`): asks the model for a JSON plan of steps, each with an agent, a tool and its input. Bad JSON is rejected, never guessed at.
- **Tools** (`tools.py`): MCP-style definitions, name plus description plus JSON input schema. `read_file`, `write_file`, `list_files`, `run_command`, `query_db` (SELECT-only SQLite), `fetch_url`, `github_issue` (public, no login). Files are sandboxed to one workspace directory and destructive commands are blocklisted.
- **Internal RAG** (`rag.py`): a small TF-IDF vector store over your `docs/` folder. Every hit carries a citation with file and line numbers, so the researcher can point at the exact rule it used.
- **Model** (`llm.py`): one interface for any OpenAI-compatible API. Swap models without touching the agents.

## Setup

Standard library only, Python 3.10+. No dependencies to install except pytest for tests.

Real runs need a model key. Free options:

```bash
export LLM_API_KEY=<your key>
export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai  # Google AI Studio (Gemini, free tier)
export LLM_MODEL=gemini-2.5-flash
```

Groq and OpenRouter free models work the same way, just change the base URL and model.

## Usage

```bash
python agent.py tools                                  # list the tools
python agent.py index                                   # index docs/ for RAG
python agent.py ask "how long are auth tokens valid?"   # ask your docs
python agent.py plan "fix the login bug and add tests"  # see the plan only
python agent.py run "fix the login bug and add tests"   # run the whole loop
```

No key yet? See the full loop with the scripted demo model:

```bash
python agent.py run "fix the login bug and add tests" --mock
```

The demo diagnoses a real planted bug: `demo/app.py` allows tokens for 300 minutes while the security policy says 30. Mock mode shows the loop; real code fixes need a real model key.

## Safety

- Agents can only write inside `--workspace` (default: current directory).
- `run_command` refuses destructive commands (`rm -rf`, `sudo`, pipes to shell, writes to `/dev/`).
- `query_db` only allows SELECT queries, opened read-only.
- Nothing is sent anywhere except the model API you configured.

## Tests

```bash
python -m pytest test_agents.py -v
```

## Next steps

- A real MCP client (mcp Python SDK) so tools can live in separate MCP servers.
- PDF ingestion for the RAG index (currently `.md` / `.txt`).
- A reviewer agent that checks the coder's diff before the tester runs.
