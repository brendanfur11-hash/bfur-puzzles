"""Recursive backtracking solver for MeowDoku."""

from collections.abc import Sequence

from .validation import (
    Coordinate,
    RegionLayout,
    validate_fixed_cats,
    validate_region_layout,
)


def solve(
    region_layout: RegionLayout,
    fixed_cats: Sequence[Coordinate] | None = None,
    limit: int = 100,
) -> list[list[Coordinate]]:
    """Return up to ``limit`` solutions, each represented by cat coordinates.

    Fixed coordinates are zero-based ``(row, column)`` pairs. A malformed
    region layout, invalid limit, or mutually incompatible fixed placement
    raises ``ValueError``. A valid but unsatisfiable puzzle returns an empty list.

    The search assigns one cat per row. Distinct-column and distinct-region
    sets plus the previous row's cat prune candidates as they are explored.
    In the worst case, at most N! column permutations are considered, with
    O(N) work per full candidate (O(N * N!) time); recursion and working state
    use O(N) space, excluding the solutions returned. The limit can reduce the
    amount of search required.
    """
    size = validate_region_layout(region_layout)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("Solution limit must be a positive integer.")

    fixed = list(fixed_cats or [])
    if not validate_fixed_cats(region_layout, fixed):
        raise ValueError("Fixed cats contain an invalid placement.")

    fixed_by_row = {row: column for row, column in fixed}
    solutions: list[list[Coordinate]] = []
    cats: list[Coordinate] = []
    used_columns: set[int] = set()
    used_regions: set[int] = set()

    def search(row: int) -> None:
        if len(solutions) >= limit:
            return
        if row == size:
            solutions.append(cats.copy())
            return

        columns = [fixed_by_row[row]] if row in fixed_by_row else range(size)
        for column in columns:
            region = region_layout[row][column]
            if column in used_columns or region in used_regions:
                continue
            if cats and abs(column - cats[-1][1]) <= 1:
                continue

            cats.append((row, column))
            used_columns.add(column)
            used_regions.add(region)
            search(row + 1)
            used_regions.remove(region)
            used_columns.remove(column)
            cats.pop()

            if len(solutions) >= limit:
                return

    search(0)
    return solutions
