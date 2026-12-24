"""Delta debugging minimiser to find the smallest failing layer subset.

TODO: owner = me, to be written by hand
"""

from __future__ import annotations

from typing import Callable

from takkar.schemas import MinimalTrigger, RunRecord


def minimise_failing_layers(
    failing_run: RunRecord,
    retest_fn: Callable[[list[str]], bool],
) -> MinimalTrigger:
    """Find the smallest subset of layers that still reproduces a failure.

    TODO: owner = me, to be written by hand

    Args:
        failing_run: The original RunRecord that failed.
        retest_fn: Callback taking a list of layer names and returning True if it still fails.

    Returns:
        A MinimalTrigger containing failing_run_id and minimal_layers.
    """
    raise NotImplementedError("TODO: owner = me, to be written by hand")
