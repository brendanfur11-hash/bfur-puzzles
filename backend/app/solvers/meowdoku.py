"""MeowDoku rules configured on the shared placement solver."""

from __future__ import annotations

from collections.abc import Sequence

from app.solver.validation import (
    Coordinate,
    RegionLayout,
    validate_fixed_cats,
    validate_region_layout,
)
from app.solvers.base_solver import solve_constraints


def solve_meowdoku(
    region_layout: RegionLayout,
    fixed_cats: Sequence[Coordinate] | None = None,
    limit: int = 100,
) -> list[list[Coordinate]]:
    """Solve MeowDoku while preserving its historical limit and validation rules."""
    size = validate_region_layout(region_layout)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("Solution limit must be a positive integer.")

    fixed = list(fixed_cats or [])
    if not validate_fixed_cats(region_layout, fixed):
        raise ValueError("Fixed cats contain an invalid placement.")

    return solve_constraints(
        size,
        row_constraints=(1,) * size,
        column_constraints=(1,) * size,
        region_matrix=region_layout,
        region_constraints={label: 1 for row in region_layout for label in row},
        adjacency_distance=1,
        fixed_pieces=fixed,
        max_solutions=limit,
    )
