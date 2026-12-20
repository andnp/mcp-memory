
import pytest

from mcp_memory.core.providers.instrumented import InstrumentedAIProvider
from tests.small.recording_provider_usage import RecordingProviderUsage

pytestmark = pytest.mark.small


@pytest.mark.asyncio
async def test_instrumented_provider_records_usage() -> None:
    class FakeProvider:
        async def ask(self, prompt: str) -> dict:
            assert prompt == "hello"
            return {"answer": "world"}

    usage = RecordingProviderUsage()
    provider = InstrumentedAIProvider(
        FakeProvider(),
        usage_repository=usage,
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
    )

    payload = await provider.ask("hello")

    assert payload == {"answer": "world"}
    assert len(usage.calls) == 1
    call = usage.calls[0]
    assert call.provider_key == "gemini-cli"
    assert call.provider_name == "Gemini CLI"
    assert call.model_name == "gemini-3-flash-preview"
    assert call.status == "success"
