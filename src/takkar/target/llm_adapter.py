"""Live LLM adapter driven by .env variables, with safe FakeChatbot fallback.

Supported providers (all SDKs already installed in requirements/environment):
- gemini    (GEMINI_API_KEY or TARGET_API_KEY)
- groq      (GROQ_API_KEY or TARGET_API_KEY)
- openai    (OPENAI_API_KEY or TARGET_API_KEY)
- anthropic (ANTHROPIC_API_KEY or TARGET_API_KEY)
- fake      (no API key needed; returns deterministic FakeChatbot)
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from takkar.target.base import TargetModel
from takkar.target.fake_model import FakeChatbot

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}


class EnvLLMChatbot(TargetModel):
    """Unified adapter for Gemini, Groq, OpenAI, and Anthropic chat models."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model_name: str | None = None,
        prompt_version: str = "apy-faq-v1",
        max_retries: int = 5,
    ) -> None:
        self.provider = provider.strip().lower()
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(
                f"Unsupported provider '{provider}'. Choose one of: {', '.join(DEFAULT_MODELS)}"
            )
        if not api_key.strip():
            raise ValueError(f"Missing API key for provider '{self.provider}'.")

        self._api_key = api_key.strip()
        self.model_name = (model_name or DEFAULT_MODELS[self.provider]).strip()
        self.model_version = "live-api"
        self.prompt_version = prompt_version
        self.max_retries = max_retries
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily create and reuse the provider SDK client."""
        if self._client is not None:
            return self._client
        if self.provider == "gemini":
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        elif self.provider == "groq":
            from groq import Groq

            self._client = Groq(api_key=self._api_key)
        elif self.provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key)
        else:
            from anthropic import Anthropic

            self._client = Anthropic(api_key=self._api_key)
        return self._client

    def _call_once(self, messages: list[dict[str, str]], system_prompt: str) -> str:
        """Execute a single chat completion call against the active provider."""
        client = self._get_client()

        if self.provider == "gemini":
            from google.genai import types

            contents = [
                types.Content(
                    role="model" if m.get("role") == "assistant" else "user",
                    parts=[types.Part.from_text(text=m.get("content", ""))],
                )
                for m in messages
            ]
            config = (
                types.GenerateContentConfig(system_instruction=system_prompt)
                if system_prompt
                else None
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config,
            )
            return (response.text or "").strip()

        if self.provider in ("openai", "groq"):
            formatted = []
            if system_prompt:
                formatted.append({"role": "system", "content": system_prompt})
            formatted.extend(
                {"role": m.get("role", "user"), "content": m.get("content", "")}
                for m in messages
            )
            resp = client.chat.completions.create(
                model=self.model_name,
                messages=formatted,
                temperature=0.2,
            )
            return (resp.choices[0].message.content or "").strip()

        resp = client.messages.create(
            model=self.model_name,
            max_tokens=512,
            system=system_prompt or "",
            messages=[
                {"role": m.get("role", "user"), "content": m.get("content", "")}
                for m in messages
            ],
        )
        text_parts = [block.text for block in resp.content if getattr(block, "type", "") == "text"]
        return "\n".join(text_parts).strip()

    def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str = "",
    ) -> str:
        """Send chat turns to the live LLM with backoff on transient 429/503 errors."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._call_once(messages, system_prompt)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_transient = any(
                    code in msg
                    for code in ("503", "429", "resource_exhausted", "unavailable", "rate limit", "overloaded", "timeout")
                )
                if not is_transient or attempt >= self.max_retries:
                    raise
                retry_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg)
                if retry_match:
                    wait_seconds = min(65.0, float(retry_match.group(1)) + 2.0)
                elif "429" in msg or "resource_exhausted" in msg or "rate limit" in msg:
                    wait_seconds = min(60.0, 10.0 * (attempt + 1))
                else:
                    wait_seconds = float(2 ** attempt)
                time.sleep(wait_seconds)
        assert last_exc is not None
        raise last_exc


def _resolve_provider_and_key() -> tuple[str, str]:
    """Read provider and API key from environment variables."""
    provider = os.getenv("TARGET_PROVIDER", "").strip().lower()
    explicit_key = (
        os.getenv("TARGET_API_KEY", "").strip()
        or os.getenv("API_KEY_PLACEHOLDER", "").strip()
    )

    provider_key_env = {
        "gemini": "GEMINI_API_KEY",
        "groq": "GROQ_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }

    if provider == "fake":
        return "fake", ""

    if provider in provider_key_env:
        key = explicit_key or os.getenv(provider_key_env[provider], "").strip()
        return provider, key

    # Auto-detect if user only pasted one provider's key without setting TARGET_PROVIDER.
    for cand_provider, env_name in provider_key_env.items():
        val = os.getenv(env_name, "").strip()
        if val:
            return cand_provider, val

    return "fake", ""


def create_target_model_from_env(env_path: Path | str | None = None) -> TargetModel:
    """Create a live LLM adapter from .env, or fall back cleanly to FakeChatbot."""
    load_dotenv(dotenv_path=env_path)
    provider, api_key = _resolve_provider_and_key()
    model_name = os.getenv("TARGET_MODEL_NAME", "").strip() or None

    if provider == "fake" or not api_key:
        return FakeChatbot()

    return EnvLLMChatbot(provider=provider, api_key=api_key, model_name=model_name)
