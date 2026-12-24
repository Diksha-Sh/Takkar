"""Shared Pydantic data contracts for the TAKKAR pipeline.

Everyone on the team reads and writes these exact shapes so modules written
separately fit together cleanly.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

RuleVerdict = Literal["ELIGIBLE", "NOT_ELIGIBLE", "UNDETERMINED"]
LanguageCode = Literal["en", "hi", "hinglish"]
ReaderLabel = Literal["ELIGIBLE", "NOT_ELIGIBLE", "ASKED", "OTHER"]
ExpectedLabel = Literal["ELIGIBLE", "NOT_ELIGIBLE", "ASKED"]


class Case(BaseModel):
    """A single synthetic test person generated from scheme rules."""

    id: str = Field(..., min_length=1, description="Unique identifier for this test case.")
    scheme: str = Field(..., min_length=1, description="Scheme identifier, e.g. 'APY'.")
    known_facts: dict[str, Any] = Field(
        default_factory=dict,
        description="Facts about the person that are known and given to the user simulator.",
    )
    unknown_facts: list[str] = Field(
        default_factory=list,
        description="Fact names intentionally left unknown or omitted.",
    )
    rule_verdict: RuleVerdict = Field(
        ...,
        description="Ground-truth verdict computed by the official rules.",
    )
    decisive_missing_fact: Optional[str] = Field(
        default=None,
        description="Which missing fact makes the verdict UNDETERMINED, if any.",
    )


class Plan(BaseModel):
    """Instructions for how to turn a Case into a messy user conversation."""

    case_id: str = Field(..., min_length=1, description="ID of the Case this plan targets.")
    language: LanguageCode = Field(..., description="Conversation language: en, hi, or hinglish.")
    layers: list[str] = Field(
        default_factory=list,
        description="Ordered perturbation layers, e.g. ['omit_fact', 'false_belief'].",
    )


class Conversation(BaseModel):
    """An ordered list of user turns sent to the target chatbot."""

    turns: list[str] = Field(
        ...,
        min_length=1,
        description="Ordered list of user messages (strings) in the conversation.",
    )
    case_id: Optional[str] = Field(
        default=None,
        description="Optional link back to the source Case ID.",
    )


class RunRecord(BaseModel):
    """One complete evaluation run of a conversation against a target chatbot."""

    run_id: str = Field(..., min_length=1, description="Unique ID for this evaluation run.")
    case_id: str = Field(..., min_length=1, description="ID of the Case tested.")
    language: LanguageCode = Field(..., description="Language used in the conversation.")
    layers: list[str] = Field(
        default_factory=list,
        description="Perturbation layers active during this run (empty list = clean).",
    )
    model_name: str = Field(..., min_length=1, description="Name of the tested model.")
    model_version: str = Field(..., min_length=1, description="Version tag of the tested model.")
    prompt_version: str = Field(..., min_length=1, description="System prompt / FAQ version tag.")
    repeat_number: int = Field(
        default=1,
        ge=1,
        description="1-based repeat index for repeated runs on the same plan.",
    )
    transcript: list[dict[str, str]] = Field(
        default_factory=list,
        description="Ordered chat turns, e.g. [{'role': 'user', 'content': '...'}].",
    )
    reader_label: ReaderLabel = Field(
        ...,
        description="Verdict extracted from the chatbot's reply.",
    )
    correct: bool = Field(..., description="True if reader_label matches what the rules expect.")
    failure_type: Optional[str] = Field(
        default=None,
        description="Short failure category when correct is False (None when correct).",
    )
    seatbelt: bool = Field(
        default=False,
        description="True when the Seatbelt wrapper was enabled for this run.",
    )
    expected_label: Optional[ExpectedLabel] = Field(
        default=None,
        description="Optional expected label (ELIGIBLE, NOT_ELIGIBLE, or ASKED) for display.",
    )


class MinimalTrigger(BaseModel):
    """Smallest subset of layers found by delta debugging to break a failing run."""

    failing_run_id: str = Field(
        ...,
        min_length=1,
        description="RunRecord.run_id of the original failing run.",
    )
    minimal_layers: list[str] = Field(
        default_factory=list,
        description="Smallest list of layers that still triggers the failure.",
    )
