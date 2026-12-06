"""Tests for the LLM client."""

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError
from openai.resources.chat.completions import Completions

from paretodo.selection.llm_client import LLMServerError, ask_server

REQUEST = httpx.Request("POST", "http://localhost/v1/chat/completions")


def test_ask_stops_when_server_unreachable(monkeypatch):
    """An unreachable server is retried, then the run is stopped with an error."""
    calls = []

    def fail(*_args, **_kwargs):
        calls.append(1)
        raise APIConnectionError(request=REQUEST)

    monkeypatch.setattr(Completions, "create", fail)
    ask = ask_server(
        model="test-model",
        base_url="http://localhost/v1",
        connection_retries=2,
        retry_wait=0,
    )

    with pytest.raises(LLMServerError):
        ask("prompt")
    assert len(calls) == 3


def test_ask_recovers_when_server_comes_back(monkeypatch):
    """A short outage is retried and the answer is returned."""
    outcomes = iter([APIConnectionError(request=REQUEST), "answer"])

    class Message:  # pylint: disable=too-few-public-methods
        """Stand-in for the reply message."""

        content = "answer"

    class Choice:  # pylint: disable=too-few-public-methods
        """Stand-in for one reply choice."""

        message = Message()

    class Reply:  # pylint: disable=too-few-public-methods
        """Stand-in for the server reply."""

        choices = [Choice()]

    def flaky(*_args, **_kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return Reply()

    monkeypatch.setattr(Completions, "create", flaky)
    ask = ask_server(model="test-model", base_url="http://localhost/v1", retry_wait=0)

    assert ask("prompt") == "answer"


def test_ask_returns_empty_string_on_timeout(monkeypatch):
    """One answer timing out counts as an invalid answer, not a dead server."""

    def time_out(*_args, **_kwargs):
        raise APITimeoutError(request=REQUEST)

    monkeypatch.setattr(Completions, "create", time_out)
    ask = ask_server(model="test-model", base_url="http://localhost/v1", retry_wait=0)

    assert ask("prompt") == ""
