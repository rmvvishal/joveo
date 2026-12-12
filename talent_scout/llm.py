"""LLM access. One place to choose the provider, add retries and a fallback.

``LLM_MODEL`` is "<provider>:<model>" (e.g. "google_genai:gemini-3.8-flash",
"anthropic:claude-haiku-5-5", "openai:gpt-5-mini"); ``init_chat_model`` picks
the right LangChain integration. Tests replace ``get_chat_model``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Type, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from .config import SETTINGS

T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=4)
def get_chat_model(name: str = "") -> BaseChatModel:
    return init_chat_model(name or SETTINGS.llm_model, temperature=0, timeout=90, max_retries=2)


def structured(schema: Type[T], messages: list[BaseMessage]) -> T:
    """Call the LLM and get a validated ``schema`` instance back.

    ``with_structured_output`` makes the provider return JSON matching the
    Pydantic schema (via tool calling / JSON mode). If validation fails, the
    call is retried up to 3 times, then the fallback model is tried.
    """
    # Retry only malformed output (pydantic / parser errors are ValueErrors). A quota or rate
    # limit error goes straight to the fallback model instead of spending more requests.
    runnable = get_chat_model().with_structured_output(schema).with_retry(
        stop_after_attempt=3, retry_if_exception_type=(ValueError,))
    if SETTINGS.llm_fallback_model:
        fallback = get_chat_model(SETTINGS.llm_fallback_model).with_structured_output(schema)
        runnable = runnable.with_fallbacks([fallback.with_retry(
            stop_after_attempt=2, retry_if_exception_type=(ValueError,))])
    result = runnable.invoke(messages)
    if isinstance(result, dict):  # some providers return a dict
        result = schema.model_validate(result)
    if result is None:
        raise ValueError(f"LLM returned no {schema.__name__}")
    return result


def with_tools(tools: list):
    """The chat model with tools bound, so it can emit tool calls."""
    runnable = get_chat_model().bind_tools(tools)
    if SETTINGS.llm_fallback_model:
        runnable = runnable.with_fallbacks([get_chat_model(SETTINGS.llm_fallback_model).bind_tools(tools)])
    return runnable


def is_quota_error(e: BaseException) -> bool:
    """True for provider quota / rate-limit errors (e.g. Gemini RESOURCE_EXHAUSTED, HTTP 429)."""
    text = f"{type(e).__name__} {e}"
    return any(k in text for k in ("RESOURCE_EXHAUSTED", "RateLimit", "rate limit", "quota", " 429"))
