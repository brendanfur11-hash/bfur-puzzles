"""LinkedIn Queens rules configured on the shared placement solver."""

from __future__ import annotations

from collections.abc import Sequence

from app.solver.validation import Coordinate, RegionLayout, validate_region_layout
from app.solvers.base_solver import solve_constraints


def solve_queens(
    region_layout: RegionLayout,
    fixed_queens: Sequence[Coordinate] | None = None,
    max_solutions: int = 2,
) -> list[list[Coordinate]]:
    """Return Queens placements with one queen per row, column, and region.

    Queens cannot touch horizontally, vertically, or diagonally. Invalid fixed
    coordinates or constraints raise ``ValueError``; an unsolvable valid board
    returns an empty list.
    """
    size = validate_region_layout(region_layout)
    if (
        not isinstance(max_solutions, int)
        or isinstance(max_solutions, bool)
        or max_solutions < 1
    ):
        raise ValueError("Solution limit must be a positive integer.")
    if fixed_queens is not None and (
        not isinstance(fixed_queens, Sequence)
        or isinstance(fixed_queens, (str, bytes))
    ):
        raise ValueError("Fixed queens must be a sequence of coordinates.")
    fixed = list(fixed_queens or [])

    try:
        return solve_constraints(
            size,
            row_constraints=(1,) * size,
            column_constraints=(1,) * size,
            region_matrix=region_layout,
            region_constraints={label: 1 for row in region_layout for label in row},
            adjacency_distance=1,
            fixed_pieces=fixed,
            max_solutions=max_solutions,
        )
    except ValueError as error:
        if str(error).startswith("Fixed piece"):
            raise ValueError(
                "Fixed queens must be in bounds and cannot share a row, column, "
                "region, or touching cells."
            ) from error
        raise
