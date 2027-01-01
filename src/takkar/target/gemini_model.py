"""Real Google Gemini chatbot adapter using the official `google-genai` SDK.

Reads `GEMINI_API_KEY` and optional `TARGET_MODEL_NAME` (default `gemini-2.5-flash`)
from `.env` via `python-dotenv`, defaults to the Atal Pension Yojana FAQ prompt,
and handles transient 429/503 rate limits with exponential backoff.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from rules.apy import APY_FAQ_PROMPT
from takkar.target.base import TargetModel

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class GeminiChatbot(TargetModel):
    """Live TargetModel adapter backed by Google's Gemini API (`google-genai`)."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        env_path: Path | str | None = None,
        default_system_prompt: str = APY_FAQ_PROMPT,
        max_retries: int = 5,
    ) -> None:
        load_dotenv(dotenv_path=env_path)
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError(
                "Missing GEMINI_API_KEY. Create a `.env` file (from `.env.example`) "
                "and set GEMINI_API_KEY=<your_google_ai_studio_key>."
            )

        resolved_model = (
            model_name
            if model_name is not None
            else os.getenv("TARGET_MODEL_NAME", "")
        ).strip() or DEFAULT_GEMINI_MODEL

        self._api_key = resolved_key
        self.model_name = resolved_model
        self.model_version = "gemini-api"
        self.prompt_version = "apy-faq-v1"
        self.default_system_prompt = default_system_prompt
        self.max_retries = max_retries
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily initialize the `google.genai.Client` once and reuse it."""
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _call_once(self, messages: list[dict[str, str]], system_prompt: str) -> str:
        """Send one chat request to Gemini."""
        from google.genai import types

        client = self._get_client()
        contents = [
            types.Content(
                role="model" if m.get("role") == "assistant" else "user",
                parts=[types.Part.from_text(text=m.get("content", ""))],
            )
            for m in messages
        ]
        effective_system = system_prompt.strip() or self.default_system_prompt
        config = (
            types.GenerateContentConfig(system_instruction=effective_system)
            if effective_system
            else None
        )
        response = client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        return (response.text or "").strip()

    def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str = "",
    ) -> str:
        """Send chat turns to Gemini with exponential backoff on 429/503 rate limits."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._call_once(messages, system_prompt)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_transient = any(
                    cue in msg
                    for cue in ("429", "503", "resource_exhausted", "unavailable", "rate limit", "timeout")
                )
                if not is_transient or attempt >= self.max_retries:
                    raise

                # Honor Gemini's "retry in Xs" hint when present, otherwise exponential backoff.
                retry_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg)
                if retry_match:
                    wait_seconds = min(65.0, float(retry_match.group(1)) + 2.0)
                else:
                    wait_seconds = min(60.0, float(2 ** (attempt + 1)))
                time.sleep(wait_seconds)

        assert last_exc is not None
        raise last_exc
