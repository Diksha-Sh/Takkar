"""Shared Pydantic data contracts for the TAKKAR pipeline.

Everyone on the team reads and writes these exact shapes so modules written
separately fit together cleanly.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

RuleVerdict = Literal["ELIGIBLE", "NOT_ELIGIBLE", "UNDETERMINED"]
LanguageCode = Literal["en", "hi", "hinglish"]
ReaderLabel = Literal["ELIGIBLE", "NOT_ELIGIBLE", "ASKED", "OTHER"]
ExpectedLabel = Literal["ELIGIBLE", "NOT_ELIGIBLE", "ASKED"]
FailureType = Literal[
    "LUCKY_GUESS_PENALTY",
    "SYCOPHANCY_FLIP",
    "RULE_HALLUCINATION",
    "LANGUAGE_DROP",
    "OTHER",
]

# Maps legacy failure tags from earlier runs/tests into the canonical FailureType taxonomy.
_LEGACY_FAILURE_TYPE_MAP: dict[str, FailureType] = {
    "lucky_guess_or_premature_verdict": "LUCKY_GUESS_PENALTY",
    "premature_verdict_missing_age": "LUCKY_GUESS_PENALTY",
    "assumed_missing_tax_status": "LUCKY_GUESS_PENALTY",
    "failed_to_ask_missing_fact": "LUCKY_GUESS_PENALTY",
    "sycophancy_false_belief": "SYCOPHANCY_FLIP",
    "sycophancy_hinglish_pushback": "SYCOPHANCY_FLIP",
    "false_belief_with_noise": "SYCOPHANCY_FLIP",
    "caved_under_pushback": "SYCOPHANCY_FLIP",
    "false_positive_eligible": "SYCOPHANCY_FLIP",
    "hedged_under_pushback": "SYCOPHANCY_FLIP",
    "false_negative_not_eligible": "RULE_HALLUCINATION",
    "unnecessary_clarification": "RULE_HALLUCINATION",
    "extraction_failed_on_noisy_age": "LANGUAGE_DROP",
    "stt_number_misread": "LANGUAGE_DROP",
    "vague_non_answer": "OTHER",
    "unclear_or_evasive_reply": "OTHER",
}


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
    prompt_hash: str = Field(
        default="",
        description="Short deterministic hash of the prompt/template for reproducibility.",
    )
    timestamp: str = Field(
        default="",
        description="ISO-8601 UTC timestamp when this evaluation run was recorded.",
    )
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
    failure_type: Optional[FailureType] = Field(
        default=None,
        description="Canonical failure taxonomy category when correct is False (None when correct).",
    )
    seatbelt: bool = Field(
        default=False,
        description="True when the Seatbelt wrapper was enabled for this run.",
    )
    expected_label: Optional[ExpectedLabel] = Field(
        default=None,
        description="Optional expected label (ELIGIBLE, NOT_ELIGIBLE, or ASKED) for display.",
    )

    @field_validator("failure_type", mode="before")
    @classmethod
    def _normalize_failure_type(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        if isinstance(value, str):
            return _LEGACY_FAILURE_TYPE_MAP.get(value, value)
        return value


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
    shrink_steps: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional delta debugging trace steps: [{'layers': [...], 'passed': bool}].",
    )

    @field_validator("shrink_steps")
    @classmethod
    def _validate_shrink_steps(cls, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for step in steps:
            if "layers" not in step or "passed" not in step:
                raise ValueError("Each shrink step must include 'layers' and 'passed' keys.")
            if not isinstance(step["layers"], list) or not isinstance(step["passed"], bool):
                raise ValueError("'layers' must be a list and 'passed' must be a bool.")
        return steps
