"""Configurable backtracking for grid-based placement puzzles.

The shared search enforces per-row and per-column piece counts, optional
region counts, optional Chebyshev-distance adjacency restrictions, and fixed
placements. With one piece per row and column, the unpruned search considers
at most N! placements and uses O(N) recursive state (excluding the supplied
board and returned solutions). More general row counts have a combinatorial
search space bounded by the product of C(N, row_count) over all rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

Coordinate = tuple[int, int]
RegionMatrix = Sequence[Sequence[int]]


def _validate_count_vector(
    name: str, values: Sequence[int] | None, board_size: int
) -> tuple[int, ...]:
    if values is None:
        return (1,) * board_size
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or len(values) != board_size
    ):
        raise ValueError(f"{name} must contain one count for each row or column.")
    if any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 0 <= value <= board_size
        for value in values
    ):
        raise ValueError(f"{name} counts must be integers between 0 and board size.")
    return tuple(values)


def _normalize_regions(
    board_size: int,
    region_matrix: RegionMatrix | None,
    region_constraints: Mapping[int, int] | None,
) -> tuple[tuple[tuple[int, ...], ...] | None, dict[int, int]]:
    if region_matrix is None:
        if region_constraints is not None:
            raise ValueError("Region constraints require a region matrix.")
        return None, {}
    if (
        not isinstance(region_matrix, Sequence)
        or isinstance(region_matrix, (str, bytes))
        or len(region_matrix) != board_size
        or any(
            not isinstance(row, Sequence)
            or isinstance(row, (str, bytes))
            or len(row) != board_size
            for row in region_matrix
        )
    ):
        raise ValueError("Region matrix must be an N x N square sequence.")

    normalized = tuple(tuple(row) for row in region_matrix)
    values = [label for row in normalized for label in row]
    if any(not isinstance(label, int) or isinstance(label, bool) for label in values):
        raise ValueError("Region identifiers must be integers.")
    labels = set(values)

    if region_constraints is None:
        targets = {label: 1 for label in labels}
    else:
        if not isinstance(region_constraints, Mapping):
            raise ValueError("Region constraints must map region IDs to counts.")
        if set(region_constraints) != labels:
            raise ValueError("Region constraints must specify every region exactly once.")
        targets = dict(region_constraints)
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value <= board_size * board_size
            for value in targets.values()
        ):
            raise ValueError("Region counts must be non-negative integers.")
    return normalized, targets


def _normalize_coordinate(coordinate: object, board_size: int) -> Coordinate:
    if (
        not isinstance(coordinate, (tuple, list))
        or len(coordinate) != 2
        or any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in coordinate
        )
    ):
        raise ValueError("Fixed pieces must be zero-based (row, column) coordinates.")
    row, column = coordinate
    if not (0 <= row < board_size and 0 <= column < board_size):
        raise ValueError("Fixed piece coordinate is outside the board.")
    return row, column


def solve_constraints(
    board_size: int,
    *,
    row_constraints: Sequence[int] | None = None,
    column_constraints: Sequence[int] | None = None,
    region_matrix: RegionMatrix | None = None,
    region_constraints: Mapping[int, int] | None = None,
    adjacency_distance: int = 0,
    fixed_pieces: Sequence[Coordinate] | None = None,
    max_solutions: int = 2,
) -> list[list[Coordinate]]:
    """Return up to ``max_solutions`` placements satisfying the constraints.

    Row and column vectors specify the exact number of pieces required in each
    respective line. If omitted, each line requires exactly one piece. When a
    region matrix is supplied, every region defaults to exactly one piece;
    ``region_constraints`` can override those targets. An adjacency distance
    of one forbids any two pieces in the same or neighboring cells.

    Invalid dimensions, constraints, or fixed placements raise ``ValueError``.
    A valid but unsatisfiable puzzle returns an empty list.
    """
    if (
        not isinstance(board_size, int)
        or isinstance(board_size, bool)
        or board_size < 1
    ):
        raise ValueError("Board size must be a positive integer.")
    if (
        not isinstance(max_solutions, int)
        or isinstance(max_solutions, bool)
        or max_solutions < 1
    ):
        raise ValueError("Solution limit must be a positive integer.")
    if (
        not isinstance(adjacency_distance, int)
        or isinstance(adjacency_distance, bool)
        or adjacency_distance < 0
    ):
        raise ValueError("Adjacency distance must be a non-negative integer.")

    row_targets = _validate_count_vector("Row constraints", row_constraints, board_size)
    column_targets = _validate_count_vector(
        "Column constraints", column_constraints, board_size
    )
    total_pieces = sum(row_targets)
    if total_pieces != sum(column_targets):
        raise ValueError("Row and column constraints must require the same piece count.")

    regions, region_targets = _normalize_regions(
        board_size, region_matrix, region_constraints
    )
    if regions is not None and sum(region_targets.values()) != total_pieces:
        raise ValueError("Region constraints must require the same total piece count.")

    if fixed_pieces is not None and (
        not isinstance(fixed_pieces, Sequence)
        or isinstance(fixed_pieces, (str, bytes))
    ):
        raise ValueError("Fixed pieces must be a sequence of coordinates.")
    fixed = [
        _normalize_coordinate(piece, board_size)
        for piece in (fixed_pieces or ())
    ]
    if len(set(fixed)) != len(fixed):
        raise ValueError("Fixed pieces contain a duplicate coordinate.")

    row_counts = [0] * board_size
    column_counts = [0] * board_size
    region_counts = {label: 0 for label in region_targets}
    for row, column in fixed:
        row_counts[row] += 1
        column_counts[column] += 1
        if regions is not None:
            region_counts[regions[row][column]] += 1

    if any(count > target for count, target in zip(row_counts, row_targets)):
        raise ValueError("Fixed pieces exceed a row constraint.")
    if any(count > target for count, target in zip(column_counts, column_targets)):
        raise ValueError("Fixed pieces exceed a column constraint.")
    if any(
        region_counts[label] > target for label, target in region_targets.items()
    ):
        raise ValueError("Fixed pieces exceed a region constraint.")
    if any(
        abs(row - other_row) <= adjacency_distance
        and abs(column - other_column) <= adjacency_distance
        for index, (row, column) in enumerate(fixed)
        for other_row, other_column in fixed[index + 1 :]
    ):
        raise ValueError("Fixed pieces violate the adjacency restriction.")

    fixed_set = set(fixed)
    placements = set(fixed)
    solutions: list[list[Coordinate]] = []

    def columns_remain_feasible() -> bool:
        for column, target in enumerate(column_targets):
            deficit = target - column_counts[column]
            if deficit < 0:
                return False
            possible_rows = sum(
                row_counts[row] < row_targets[row]
                and (row, column) not in placements
                for row in range(board_size)
            )
            if deficit > possible_rows:
                return False
        return True

    def search_row(row: int) -> None:
        if len(solutions) >= max_solutions:
            return
        if row == board_size:
            if (
                row_counts == list(row_targets)
                and column_counts == list(column_targets)
                and all(
                    region_counts[label] == target
                    for label, target in region_targets.items()
                )
            ):
                solutions.append(sorted(placements))
            return

        needed = row_targets[row] - row_counts[row]
        available_columns = [
            column
            for column in range(board_size)
            if (row, column) not in fixed_set
        ]
        if needed < 0 or needed > len(available_columns):
            return
        if needed == 0:
            search_row(row + 1)
            return

        for selected_columns in combinations(available_columns, needed):
            added: list[Coordinate] = []
            is_valid = True
            for column in selected_columns:
                coordinate = (row, column)
                if column_counts[column] >= column_targets[column]:
                    is_valid = False
                    break
                region = regions[row][column] if regions is not None else None
                if (
                    region is not None
                    and region_counts[region] >= region_targets[region]
                ):
                    is_valid = False
                    break
                if adjacency_distance and any(
                    abs(row - other_row) <= adjacency_distance
                    and abs(column - other_column) <= adjacency_distance
                    for other_row, other_column in placements
                ):
                    is_valid = False
                    break

                placements.add(coordinate)
                added.append(coordinate)
                row_counts[row] += 1
                column_counts[column] += 1
                if region is not None:
                    region_counts[region] += 1

            if is_valid and columns_remain_feasible():
                search_row(row + 1)

            for added_row, added_column in reversed(added):
                placements.remove((added_row, added_column))
                row_counts[added_row] -= 1
                column_counts[added_column] -= 1
                if regions is not None:
                    region_counts[regions[added_row][added_column]] -= 1

            if len(solutions) >= max_solutions:
                return

    search_row(0)
    return solutions
