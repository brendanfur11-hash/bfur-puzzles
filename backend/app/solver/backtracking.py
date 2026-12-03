"""Backward-compatible entry point for the MeowDoku solver.

The implementation lives in ``app.solvers.meowdoku`` and delegates to the
shared constraint solver.
"""

from collections.abc import Sequence

from app.solvers.meowdoku import solve_meowdoku
from .validation import Coordinate, RegionLayout


def solve(
    region_layout: RegionLayout,
    fixed_cats: Sequence[Coordinate] | None = None,
    limit: int = 100,
) -> list[list[Coordinate]]:
    """Return up to ``limit`` solutions, each represented by cat coordinates.

    Fixed coordinates are zero-based ``(row, column)`` pairs. A malformed
    region layout, invalid limit, or mutually incompatible fixed placement
    raises ``ValueError``. A valid but unsatisfiable puzzle returns an empty list.

    This legacy entry point preserves the original public signature and
    delegates the search to the reusable solver infrastructure.
    """
    return solve_meowdoku(region_layout, fixed_cats=fixed_cats, limit=limit)
