"""LLM client reliability policy: transient-only retries, circuit breaker, Groq models."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from tenacity import wait_none

from finsight.config import Settings
from finsight.errors import CircuitOpenError, LLMError, LLMRateLimitError
from finsight.llm.circuit_breaker import _breakers
from finsight.llm.client import GroqClient, OpenAIClient
from finsight.llm.router import LLMRouter, TaskComplexity

_REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _status_error(cls: type[openai.APIStatusError], code: int) -> openai.APIStatusError:
    return cls("boom", response=httpx.Response(code, request=_REQ), body=None)


def _ok_response(text: str = "hi") -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    return resp


@pytest.fixture(autouse=True)
def _fast_retries():
    _breakers.clear()
    with patch("finsight.llm.client.wait_exponential", return_value=wait_none()):
        yield
    _breakers.clear()


@pytest.mark.asyncio
async def test_auth_error_is_not_retried() -> None:
    client = OpenAIClient(api_key="sk-bad", model="gpt-4o-mini")
    create = AsyncMock(side_effect=_status_error(openai.AuthenticationError, 401))
    with (
        patch.object(client._client.chat.completions, "create", create),
        pytest.raises(LLMError),
    ):
        await client.generate("q")
    assert create.await_count == 1


@pytest.mark.asyncio
async def test_transient_error_is_retried_then_succeeds() -> None:
    client = OpenAIClient(api_key="sk", model="gpt-4o-mini")
    create = AsyncMock(
        side_effect=[_status_error(openai.InternalServerError, 500), _ok_response("done")]
    )
    with patch.object(client._client.chat.completions, "create", create):
        assert await client.generate("q") == "done"
    assert create.await_count == 2


@pytest.mark.asyncio
async def test_rate_limit_maps_to_llm_rate_limit_error() -> None:
    client = OpenAIClient(api_key="sk", model="gpt-4o-mini")
    create = AsyncMock(side_effect=_status_error(openai.RateLimitError, 429))
    with (
        patch.object(client._client.chat.completions, "create", create),
        pytest.raises(LLMRateLimitError),
    ):
        await client.generate("q")
    assert create.await_count == 3


@pytest.mark.asyncio
async def test_circuit_opens_after_repeated_outages() -> None:
    client = OpenAIClient(api_key="sk", model="gpt-4o-mini")
    create = AsyncMock(side_effect=_status_error(openai.InternalServerError, 503))
    with patch.object(client._client.chat.completions, "create", create):
        for _ in range(5):
            with pytest.raises(LLMError):
                await client.generate("q")
        calls = create.await_count
        with pytest.raises(CircuitOpenError):
            await client.generate("q")
    assert create.await_count == calls  # fail fast: no upstream call while open


def test_groq_uses_groq_model_names_and_base_url() -> None:
    settings = Settings(groq_api_key="gsk-test")
    router = LLMRouter(settings)
    cheap = router.get_client(TaskComplexity.LOW)
    premium = router.get_client(TaskComplexity.HIGH)
    assert isinstance(cheap, GroqClient)
    assert cheap.model == settings.llm_groq_cheap_model != settings.llm_cheap_model
    assert premium.model == settings.llm_groq_premium_model
    assert "groq.com" in str(cheap._client.base_url)


def test_sdk_retries_disabled() -> None:
    client = OpenAIClient(api_key="sk", model="gpt-4o-mini")
    assert client._client.max_retries == 0
