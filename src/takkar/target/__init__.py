"""Target chatbot adapters for TAKKAR."""

from takkar.target.base import TargetModel
from takkar.target.fake_model import FakeChatbot

__all__ = ["TargetModel", "FakeChatbot"]
