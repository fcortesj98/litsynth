"""Translate provider errors into litsynth errors with actionable messages."""

from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import ollama
import openai
from langchain_core.exceptions import ModelAuthenticationError, ModelPermissionDeniedError

from litsynth.core.errors import LLMAuthenticationError

_UNAUTHORIZED = {401, 403}


@contextmanager
def translate_llm_errors() -> Iterator[None]:
    """Turn 401/403 responses from any backend into `LLMAuthenticationError`.

    LangChain integrations raise the provider-agnostic ``ModelAuthenticationError`` (401) and
    ``ModelPermissionDeniedError`` (403); raw SDK and HTTP errors are handled as a fallback.
    """
    try:
        yield
    except (ModelAuthenticationError, openai.AuthenticationError) as error:
        raise LLMAuthenticationError("HTTP 401") from error
    except (ModelPermissionDeniedError, openai.PermissionDeniedError) as error:
        raise LLMAuthenticationError("HTTP 403") from error
    except httpx.HTTPStatusError as error:
        if error.response.status_code in _UNAUTHORIZED:
            raise LLMAuthenticationError(f"HTTP {error.response.status_code}") from error
        raise
    except ollama.ResponseError as error:
        if error.status_code in _UNAUTHORIZED:
            raise LLMAuthenticationError(f"HTTP {error.status_code}") from error
        raise
