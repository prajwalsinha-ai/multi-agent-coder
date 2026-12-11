"""LLM backends for multi-agent-coder.

Agents talk to a model through one small interface, so the model can be
swapped without touching the planner or the workers. Real runs use any
OpenAI-compatible API. Demo runs and tests use MockClient, a scripted
stand-in that is clearly labelled and never pretends to be a real model.
"""

import json
import os
import urllib.error
import urllib.request


class LLMError(Exception):
    """Raised when the model cannot be reached or configured."""


class LLMClient:
    """One method: send messages, get the model's text reply back."""

    def complete(self, messages):
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    """Any OpenAI-compatible chat API: OpenAI, Groq, OpenRouter, Google AI
    Studio's OpenAI-compatible endpoint. Needs an API key."""

    def __init__(self, api_key, base_url, model):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def complete(self, messages):
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            raise LLMError("model API error %s: %s" % (
                e.code, e.read().decode("utf-8", "replace")[:300]))
        except urllib.error.URLError as e:
            raise LLMError("could not reach model API: %s" % e.reason)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("unexpected model API response")


class MockClient(LLMClient):
    """Scripted replies for --mock demo runs and tests.

    `script` maps a substring of the last user message to a reply. Prompts
    carry markers (PLANNER:, SUMMARY:) so the demo is deterministic.
    """

    def __init__(self, script):
        self.script = script

    def complete(self, messages):
        last = messages[-1]["content"]
        for key, reply in self.script.items():
            if key in last:
                return reply
        return self.script.get("__default__", "[]")


def client_from_env():
    """Build the real client from LLM_API_KEY / LLM_BASE_URL / LLM_MODEL."""
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise LLMError(
            "LLM_API_KEY is not set. Get a free key (Google AI Studio, Groq "
            "or OpenRouter free models), then export LLM_API_KEY=<key>. "
            "Or run with --mock to see the loop without a model."
        )
    return OpenAICompatibleClient(
        key,
        os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
        os.environ.get("LLM_MODEL", "gpt-4o-mini"),
    )
