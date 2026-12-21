"""LLMClient protocol + Anthropic, OpenAI and Groq implementations.

Reliability policy (shared by every client):
- Only *transient* failures are retried (connection errors, timeouts, 429, 5xx).
  An invalid key or a bad request fails immediately instead of after ~20 s of backoff.
- The SDKs' own retries are disabled (``max_retries=0``) so the two retry layers
  do not multiply into up to nine attempts.
- A per-provider/model circuit breaker fails fast while the upstream is down.
- Token usage and cost go through ``cost_tracker`` — the single pricing table.
  (Request counts are recorded once, by the router.)
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Protocol, TypeVar, cast, runtime_checkable

import anthropic
import openai
import structlog
from anthropic import NOT_GIVEN, AsyncAnthropic
from anthropic.types import MessageParam
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletionChunk
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from finsight.errors import CircuitOpenError, LLMError, LLMRateLimitError
from finsight.llm.circuit_breaker import get_breaker
from finsight.llm.cost_tracker import record_usage
from finsight.obs.metrics import llm_latency_seconds

logger = structlog.get_logger()

_T = TypeVar("_T")

_DEFAULT_TIMEOUT = 60.0
_MAX_ATTEMPTS = 3

# Exceptions worth retrying. Auth, permission, bad-request and not-found errors are not.
_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.RateLimitError,
    openai.InternalServerError,
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)
_RATE_LIMIT_ERRORS: tuple[type[BaseException], ...] = (
    openai.RateLimitError,
    anthropic.RateLimitError,
)


@runtime_checkable
class LLMClient(Protocol):
    """Minimal protocol all LLM clients must satisfy."""

    provider: str
    model: str

    async def generate(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str: ...

    def stream(
        self, prompt: str, *, system: str = "", max_tokens: int = 1024
    ) -> AsyncIterator[str]: ...

    async def embed(self, text: str) -> list[float]: ...


class _BaseClient:
    provider: str = "unknown"
    model: str

    async def _call_with_policy(self, call: Callable[[], Awaitable[_T]]) -> _T:
        """Run ``call`` with circuit breaking + transient-only retries; map errors."""
        breaker = get_breaker(f"llm:{self.provider}:{self.model}")
        breaker.check()  # raises CircuitOpenError while the upstream is failing
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception_type(_TRANSIENT_ERRORS),
                stop=stop_after_attempt(_MAX_ATTEMPTS),
                wait=wait_exponential(multiplier=1, min=2, max=10),
                reraise=True,
            ):
                with attempt:
                    result = await call()
        except _RATE_LIMIT_ERRORS as exc:
            breaker.record_failure()
            raise LLMRateLimitError(f"{self.provider} rate limit: {exc}") from exc
        except _TRANSIENT_ERRORS as exc:
            breaker.record_failure()
            raise LLMError(f"{self.provider} API error: {exc}") from exc
        except CircuitOpenError:
            raise
        except Exception as exc:
            # Non-transient (auth, bad request…): a config problem, not an outage,
            # so it does not trip the breaker.
            raise LLMError(f"{self.provider} API error: {exc}") from exc
        breaker.record_success()
        return result

    def _record_metrics(self, input_tokens: int, output_tokens: int, latency: float) -> None:
        record_usage(
            model=self.model,
            provider=self.provider,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        llm_latency_seconds.labels(provider=self.provider, model=self.model).observe(latency)


class AnthropicClient(_BaseClient):
    """Anthropic Claude implementation of LLMClient."""

    provider = "anthropic"

    def __init__(self, api_key: str, model: str, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self.model = model
        self._client = AsyncAnthropic(api_key=api_key, max_retries=0, timeout=timeout)

    async def generate(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        start = time.perf_counter()
        messages: list[MessageParam] = [{"role": "user", "content": prompt}]

        async def _call() -> str:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=messages,
                # The API rejects system=null; omit the field when there is no system prompt.
                system=system or NOT_GIVEN,
            )
            text = "".join(getattr(block, "text", "") for block in response.content)
            self._record_metrics(
                response.usage.input_tokens,
                response.usage.output_tokens,
                time.perf_counter() - start,
            )
            return text

        return await self._call_with_policy(_call)

    async def stream(
        self, prompt: str, *, system: str = "", max_tokens: int = 1024
    ) -> AsyncGenerator[str, None]:
        messages: list[MessageParam] = [{"role": "user", "content": prompt}]
        get_breaker(f"llm:{self.provider}:{self.model}").check()
        try:
            async with self._client.messages.stream(
                model=self.model,
                max_tokens=max_tokens,
                messages=messages,
                system=system or NOT_GIVEN,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as exc:
            raise LLMError(f"Anthropic stream error: {exc}") from exc

    async def embed(self, text: str) -> list[float]:
        raise NotImplementedError("Use sentence-transformers for embeddings, not the Anthropic API")


class OpenAIClient(_BaseClient):
    """OpenAI implementation of LLMClient."""

    provider = "openai"
    _base_url: str | None = None

    def __init__(self, api_key: str, model: str, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self.model = model
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=self._base_url, max_retries=0, timeout=timeout
        )

    @staticmethod
    def _messages(prompt: str, system: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate(self, prompt: str, *, system: str = "", max_tokens: int = 1024) -> str:
        start = time.perf_counter()
        messages = self._messages(prompt, system)

        async def _call() -> str:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
            )
            text = response.choices[0].message.content or ""
            usage = response.usage
            if usage:
                self._record_metrics(
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    time.perf_counter() - start,
                )
            return text

        return await self._call_with_policy(_call)

    async def stream(
        self, prompt: str, *, system: str = "", max_tokens: int = 1024
    ) -> AsyncGenerator[str, None]:
        messages = self._messages(prompt, system)
        get_breaker(f"llm:{self.provider}:{self.model}").check()
        try:
            raw = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                stream=True,
            )
            stream = cast(AsyncStream[ChatCompletionChunk], raw)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as exc:
            raise LLMError(f"{self.provider} stream error: {exc}") from exc

    async def embed(self, text: str) -> list[float]:
        raise NotImplementedError("Use sentence-transformers for embeddings")


class GroqClient(OpenAIClient):
    """Groq implementation — OpenAI-compatible API, different base URL."""

    provider = "groq"
    _base_url = "https://api.groq.com/openai/v1"
