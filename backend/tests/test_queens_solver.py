import pytest

from app.solvers.queens import solve_queens

FOUR_BY_FOUR_REGIONS = [
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [2, 2, 3, 3],
    [2, 2, 3, 3],
]


def test_queens_solver_finds_valid_solutions_with_a_limit() -> None:
    solutions = solve_queens(FOUR_BY_FOUR_REGIONS, max_solutions=2)

    assert solutions == [
        [(0, 1), (1, 3), (2, 0), (3, 2)],
        [(0, 2), (1, 0), (2, 3), (3, 1)],
    ]


@pytest.mark.parametrize(
    "fixed_queens",
    [
        [(0, 0), (0, 2)],
        [(0, 0), (2, 0)],
        [(0, 0), (1, 1)],
        [(0, 1), (1, 2)],
        [(-1, 0)],
    ],
)
def test_queens_solver_rejects_invalid_fixed_queens(
    fixed_queens: list[tuple[int, int]],
) -> None:
    with pytest.raises(ValueError, match="Fixed queens"):
        solve_queens(FOUR_BY_FOUR_REGIONS, fixed_queens=fixed_queens)


def test_queens_solver_returns_no_solution_for_a_valid_unsatisfiable_board() -> None:
    regions = [
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [2, 2, 3, 3],
        [2, 2, 3, 3],
    ]

    assert solve_queens(regions, fixed_queens=[(0, 0)]) == []
