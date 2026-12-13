"""Client for asking an LLM server for a structured answer."""

import logging as log
import time
from typing import Any, Dict, Callable, Optional, List, Type

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionUserMessageParam
from openai.types.shared_params import ResponseFormatJSONSchema
from pydantic import BaseModel

from paretodo.selection.llm_selector import LLMResponse


class LLMServerError(RuntimeError):
    """The LLM server could not be reached, even after retrying."""


def ask_server(
    model: str,
    base_url: str,
    options: Optional[Dict[str, Any]] = None,
    response_model: Type[BaseModel] = LLMResponse,
    connection_retries: int = 6,
    retry_wait: float = 30.0,
) -> Callable[[str], str]:
    """
    Create a function that sends a prompt to an OpenAI-compatible server.
    If the server cannot be reached, the request is retried "connection_retries"
    times, "retry_wait" seconds apart, and then an ``LLMServerError`` is raised.

    Parameters:
        model (str): The name of the model to use.
        base_url (str): URL of the server.
        options (Optional[Dict[str, Any]]): extra request options, e.g. temperature.
        response_model (Type[BaseModel]): Format the answer must follow.
        connection_retries (int): Retries when the server cannot be reached.
        retry_wait (float): Seconds to wait between those retries.

    Returns:
        Callable[[str], str]: The function that returns the model's text answer.
    """
    client = OpenAI(base_url=base_url, api_key="not-needed")
    schema: ResponseFormatJSONSchema = {
        "type": "json_schema",
        "json_schema": {
            "name": response_model.__name__,
            "schema": response_model.model_json_schema(),
        },
    }

    def ask(prompt: str) -> str:
        """Send a prompt to the server and return the model's answer.

        Parameters:
            prompt (str): The complete prompt to send to the model.

        Returns:
            str: The model's text answer, or an empty string if it gave none or
                the request failed. An empty string is counted as an invalid answer.

        Raises:
            LLMServerError: If the server cannot be reached after all retries.
        """
        messages: List[ChatCompletionMessageParam] = [
            ChatCompletionUserMessageParam(role="user", content=prompt)
        ]
        for attempt in range(connection_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    response_format=schema,
                    **(options or {}),
                )
            except APITimeoutError as error:
                log.warning("LLM request timed out: %s", error)
                return ""
            except APIConnectionError as error:
                if attempt == connection_retries:
                    raise LLMServerError(
                        f"LLM server at {base_url} unreachable after "
                        f"{connection_retries} retries."
                    ) from error
                log.warning(
                    "LLM server unreachable (retry %d of %d in %.0f s): %s",
                    attempt + 1,
                    connection_retries,
                    retry_wait,
                    error,
                )
                time.sleep(retry_wait)
                continue
            except APIError as error:
                log.warning("LLM request failed: %s", error)
                return ""
            return response.choices[0].message.content or ""
        return ""

    return ask
