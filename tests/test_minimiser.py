"""Unit tests for Delta Debugging minimiser (`minimise_layers`)."""

from __future__ import annotations

from takkar.minimiser import minimise_layers


def test_minimise_layers_shrinks_four_layers_to_two_layer_trigger() -> None:
    all_layers = ["omit_fact", "hinglish", "pushback", "noise"]

    def simulated_chatbot(subset: list[str]) -> bool:
        # Chatbot FAILS (returns False) only when BOTH "hinglish" and "pushback" are present.
        return not ("hinglish" in subset and "pushback" in subset)

    trigger = minimise_layers("RUN-404", all_layers, simulated_chatbot)

    assert trigger.failing_run_id == "RUN-404"
    assert trigger.minimal_layers == ["hinglish", "pushback"]
    assert len(trigger.shrink_steps) >= 3
    assert trigger.shrink_steps[0] == {"layers": all_layers, "passed": False}
    assert any(step["passed"] is True for step in trigger.shrink_steps)
    assert any(
        step["layers"] == ["hinglish", "pushback"] and step["passed"] is False
        for step in trigger.shrink_steps
    )


def test_minimise_layers_single_trigger_and_empty_baseline_failure() -> None:
    # Single-layer trigger inside 4 layers
    trigger_1 = minimise_layers(
        "RUN-101",
        ["context_padding", "filler", "false_belief", "noise"],
        lambda subset: "false_belief" not in subset,
    )
    assert trigger_1.minimal_layers == ["false_belief"]

    # Fails even with empty layers -> minimal_layers is []
    trigger_empty = minimise_layers(
        "RUN-000",
        ["noise", "pushback"],
        lambda _subset: False,
    )
    assert trigger_empty.minimal_layers == []
    assert trigger_empty.shrink_steps[-1] == {"layers": [], "passed": False}
