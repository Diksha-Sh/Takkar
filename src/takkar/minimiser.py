"""Delta debugging (ddmin) minimiser to find the smallest failing layer subset."""

from __future__ import annotations

from typing import Callable

from takkar.schemas import MinimalTrigger, RunRecord


def _ddmin(
    items: list[str],
    test_fn: Callable[[list[str]], bool],
) -> list[str]:
    """Classic Zeller-Hildebrandt delta debugging algorithm (1-minimal subset)."""
    if not items:
        return []
    if test_fn([]):
        return []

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
        # First check if any single chunk already triggers the failure.
        for subset in subsets:
            if subset and test_fn(subset):
                current = subset
                n = 2
                shrank = True
                break

        # Otherwise check if removing a chunk (its complement) still fails.
        if not shrank:
            for complement in complements:
                if complement and test_fn(complement):
                    current = complement
                    n = max(n - 1, 2)
                    shrank = True
                    break

        if not shrank:
            if n >= len(current):
                break
            n = min(len(current), n * 2)

    return current


def minimise_failing_layers(
    failing_run: RunRecord,
    retest_fn: Callable[[list[str]], bool],
) -> MinimalTrigger:
    """Find the smallest subset of layers that still reproduces a failure."""
    memo: dict[tuple[str, ...], bool] = {}

    def cached_retest(layers: list[str]) -> bool:
        key = tuple(layers)
        if key not in memo:
            memo[key] = bool(retest_fn(list(layers)))
        return memo[key]

    minimal_layers = _ddmin(list(failing_run.layers), cached_retest)
    return MinimalTrigger(
        failing_run_id=failing_run.run_id,
        minimal_layers=minimal_layers,
    )
