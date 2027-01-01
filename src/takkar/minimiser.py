"""Delta debugging (ddmin) minimiser to find the smallest failing layer subset."""

from __future__ import annotations

from typing import Any, Callable

from takkar.schemas import MinimalTrigger, RunRecord


def _ddmin_with_trace(
    items: list[str],
    fails_fn: Callable[[list[str]], bool],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Classic Zeller-Hildebrandt delta debugging algorithm with step-by-step trace.

    Args:
        items: Full list of perturbation layers from a failing run.
        fails_fn: Returns True if `subset` STILL FAILS, False if it PASSES.

    Returns:
        (minimal_layers, shrink_steps) where each step is {"layers": [...], "passed": bool}.
    """
    shrink_steps: list[dict[str, Any]] = []
    memo: dict[tuple[str, ...], bool] = {}

    def probe(subset: list[str]) -> bool:
        """Probe a subset once (memoized) and record whether it failed or passed."""
        key = tuple(subset)
        if key not in memo:
            still_fails = bool(fails_fn(list(subset)))
            memo[key] = still_fails
            shrink_steps.append({"layers": list(subset), "passed": not still_fails})
        return memo[key]

    if not items:
        return [], shrink_steps

    # Step 1: Record the full failing layer set so the UI trace starts from the original failure.
    probe(items)

    # Check if the chatbot fails even with zero layers applied.
    if probe([]):
        return [], shrink_steps

    current = list(items)
    n = 2
    while len(current) >= 2:
        chunk_size = max(1, len(current) // n)
        subsets: list[list[str]] = []
        complements: list[list[str]] = []

        for start in range(0, len(current), chunk_size):
            end = min(len(current), start + chunk_size)
            subsets.append(current[start:end])
            complements.append(current[:start] + current[end:])

        shrank = False
        # First try each half/chunk alone to see if it already triggers the failure.
        for subset in subsets:
            if subset and probe(subset):
                current = subset
                n = 2
                shrank = True
                break

        # Otherwise try removing each chunk (testing its complement).
        if not shrank:
            for complement in complements:
                if complement and probe(complement):
                    current = complement
                    n = max(n - 1, 2)
                    shrank = True
                    break

        if not shrank:
            if n >= len(current):
                break
            n = min(len(current), n * 2)

    return current, shrink_steps


def minimise_layers(
    failing_run_id: str,
    layers: list[str],
    test_fn: Callable[[list[str]], bool],
) -> MinimalTrigger:
    """Find the smallest subset of `layers` that still causes `test_fn` to fail.

    Args:
        failing_run_id: ID of the original failing RunRecord.
        layers: Full list of perturbation layers that failed together.
        test_fn: Callback returning True if the chatbot PASSES, False if it FAILS.

    Returns:
        A MinimalTrigger containing `minimal_layers` and `shrink_steps`.
    """
    minimal_layers, shrink_steps = _ddmin_with_trace(
        list(layers),
        fails_fn=lambda subset: not bool(test_fn(subset)),
    )
    return MinimalTrigger(
        failing_run_id=failing_run_id,
        minimal_layers=minimal_layers,
        shrink_steps=shrink_steps,
    )


def minimise_failing_layers(
    failing_run: RunRecord,
    retest_fn: Callable[[list[str]], bool],
) -> MinimalTrigger:
    """Compatibility wrapper where `retest_fn(subset)` returns True if it FAILS."""
    minimal_layers, shrink_steps = _ddmin_with_trace(
        list(failing_run.layers),
        fails_fn=retest_fn,
    )
    return MinimalTrigger(
        failing_run_id=failing_run.run_id,
        minimal_layers=minimal_layers,
        shrink_steps=shrink_steps,
    )
