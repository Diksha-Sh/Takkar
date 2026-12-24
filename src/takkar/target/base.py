"""Common adapter interface for any chatbot under test.

Both FakeChatbot and future real-API adapters (OpenAI, Gemini, etc.) inherit
from TargetModel so the rest of TAKKAR can talk to them identically.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TargetModel(ABC):
    """Abstract base class for a target financial chatbot."""

    model_name: str
    model_version: str
    prompt_version: str

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str = "",
    ) -> str:
        """Send chat turns to the model and return the assistant's reply text.

        Args:
            messages: Ordered list of {'role': 'user' | 'assistant', 'content': '...'} dicts.
            system_prompt: Optional system instructions / scheme FAQ text.

        Returns:
            Plain-text reply from the chatbot.
        """
