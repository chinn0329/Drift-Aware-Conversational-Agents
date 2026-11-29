import asyncio
import re
from src.pipeline.backends import LLMBackend

def _shrink(messages, max_chars=14000):
    """Keep every user message intact; shorten OLD assistant replies if the history is too big."""
    msgs = [dict(m) for m in messages]
    total = lambda: sum(len(m["content"]) for m in msgs)
    if total() <= max_chars:
        return msgs
    for m in msgs[:-1]:
        if m["role"] == "assistant" and len(m["content"]) > 800:
            m["content"] = m["content"][:800] + " ...[truncated]"
            if total() <= max_chars:
                break
    return msgs

class BackendLLM:
    """Adapter: A's sync LLMBackend.generate() -> async chat() used by the orchestrator."""

    def __init__(self, provider=None, model_name=None, temperature=0.7, max_tokens=1500):
        self.backend = LLMBackend(provider=provider, model_name=model_name)
        orig = self.backend.generate
        def gen(messages, temperature=0.7, max_tokens=512):
            return orig(_shrink(messages), temperature, max_tokens)
        self.backend.generate = gen      # also covers A's feature calls, which use llm.backend
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def chat(self, messages: list[dict]) -> str:
        # generate() blocks (network + time.sleep retries), so run it in a worker thread.
        text = await asyncio.to_thread(
            self.backend.generate, messages, self.temperature, self.max_tokens
        )
        # Some reasoning models (e.g. Qwen) return <think>...</think>; hide it from the UI.
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text or "(model returned an empty reply)"


class EchoLLM:  # offline testing, no API cost
    async def chat(self, messages):
        return f"(echo) {messages[-1]['content'][:80]}"