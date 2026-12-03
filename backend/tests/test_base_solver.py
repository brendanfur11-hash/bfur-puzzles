import pytest

from app.solvers.base_solver import solve_constraints


def test_shared_solver_supports_row_and_column_counts_without_regions() -> None:
    solutions = solve_constraints(
        2,
        row_constraints=[2, 0],
        column_constraints=[1, 1],
        max_solutions=2,
    )

    assert solutions == [[(0, 0), (0, 1)]]


def test_shared_solver_supports_optional_regions_and_fixed_pieces() -> None:
    regions = [[0, 1], [0, 1]]

    solutions = solve_constraints(
        2,
        region_matrix=regions,
        fixed_pieces=[(0, 0), (1, 1)],
        max_solutions=2,
    )

    assert solutions == [[(0, 0), (1, 1)]]


def test_shared_solver_detects_adjacent_fixed_pieces() -> None:
    with pytest.raises(ValueError, match="adjacency"):
        solve_constraints(
            2,
            row_constraints=[1, 1],
            column_constraints=[1, 1],
            adjacency_distance=1,
            fixed_pieces=[(0, 0), (1, 1)],
        )


def test_shared_solver_rejects_mismatched_constraint_totals() -> None:
    with pytest.raises(ValueError, match="same piece count"):
        solve_constraints(
            3,
            row_constraints=[1, 1, 0],
            column_constraints=[1, 1, 1],
        )
