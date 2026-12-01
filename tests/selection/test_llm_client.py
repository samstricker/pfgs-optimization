"""Tests for the LLM client."""

import httpx
from openai import APIConnectionError
from openai.resources.chat.completions import Completions

from paretodo.selection.llm_client import ask_server


def test_ask_returns_empty_string_when_request_fails(monkeypatch):
    """A failed request returns an empty string instead of crashing the run."""

    def fail(*args, **kwargs):
        raise APIConnectionError(
            request=httpx.Request("POST", "http://localhost/v1/chat/completions")
        )

    monkeypatch.setattr(Completions, "create", fail)
    ask = ask_server(model="test-model", base_url="http://localhost/v1")

    assert ask("prompt") == ""
