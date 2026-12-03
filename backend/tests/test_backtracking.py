import pytest

from app.solver.backtracking import solve
from app.solver.validation import validate_fixed_cats, validate_solution


FOUR_BY_FOUR_REGIONS = [
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [2, 2, 3, 3],
    [2, 2, 3, 3],
]

SIX_BY_SIX_REGIONS = [
    [row for _ in range(6)]
    for row in range(6)
]


def test_solves_puzzle_with_one_solution() -> None:
    fixed = [(0, 1), (1, 3), (2, 0)]

    solutions = solve(FOUR_BY_FOUR_REGIONS, fixed_cats=fixed)

    assert solutions == [[(0, 1), (1, 3), (2, 0), (3, 2)]]
    assert validate_solution(FOUR_BY_FOUR_REGIONS, solutions[0])


def test_solves_valid_six_by_six_board() -> None:
    solutions = solve(SIX_BY_SIX_REGIONS, limit=2)

    assert solutions
    assert validate_solution(SIX_BY_SIX_REGIONS, solutions[0])


def test_solves_valid_twelve_by_twelve_board() -> None:
    regions = [[row for _ in range(12)] for row in range(12)]
    fixed = [
        (row, column)
        for row, column in enumerate([0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11])
    ]

    solutions = solve(regions, fixed_cats=fixed, limit=1)

    assert solutions == [fixed]
    assert validate_solution(regions, solutions[0])


def test_solves_board_with_unequal_region_sizes() -> None:
    regions = [
        [row for _ in range(4)]
        for row in range(4)
    ]
    regions[0][0] = 1
    fixed = [(0, 1), (1, 3), (2, 0), (3, 2)]

    solutions = solve(regions, fixed_cats=fixed)

    assert solutions == [fixed]
    assert validate_solution(regions, solutions[0])


def test_returns_no_solutions_for_valid_but_unsatisfiable_fixed_cats() -> None:
    assert validate_fixed_cats(FOUR_BY_FOUR_REGIONS, [(0, 0)])
    assert solve(FOUR_BY_FOUR_REGIONS, fixed_cats=[(0, 0)]) == []


@pytest.mark.parametrize(
    "fixed",
    [
        [(0, 0), (0, 2)],  # duplicate row
        [(0, 0), (2, 0)],  # duplicate column
        [(0, 0), (1, 1)],  # duplicate region
        [(0, 1), (1, 2)],  # diagonal touching
        [(-1, 0)],  # out of bounds
    ],
)
def test_rejects_invalid_fixed_cats(fixed: list[tuple[int, int]]) -> None:
    with pytest.raises(ValueError, match="Fixed cats"):
        solve(FOUR_BY_FOUR_REGIONS, fixed_cats=fixed)


def test_validator_rejects_diagonally_touching_cats() -> None:
    column_regions = [[column for column in range(4)] for _ in range(4)]

    assert not validate_solution(column_regions, [(0, 0), (1, 1), (2, 3), (3, 2)])


def test_rejects_cats_in_same_region_without_other_conflicts() -> None:
    fixed = [(0, 0), (2, 4)]
    regions = [
        [(row + column) % 6 for column in range(6)]
        for row in range(6)
    ]

    assert regions[0][0] == regions[2][4]
    assert abs(fixed[0][0] - fixed[1][0]) > 1
    assert abs(fixed[0][1] - fixed[1][1]) > 1
    assert not validate_fixed_cats(regions, fixed)


def test_reports_multiple_solutions_up_to_requested_limit() -> None:
    regions = [
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [2, 2, 3, 3],
        [2, 2, 3, 3],
    ]

    solutions = solve(regions, limit=2)

    assert len(solutions) == 2
    assert solutions[0] != solutions[1]
    assert all(validate_solution(regions, solution) for solution in solutions)


@pytest.mark.parametrize(
    "cats",
    [
        [(0, 0), (0, 2), (2, 1), (3, 3)],  # duplicate rows
        [(0, 0), (1, 0), (2, 2), (3, 3)],  # duplicate columns
        [(0, 0), (1, 1), (2, 2), (3, 3)],  # duplicate regions
    ],
)
def test_validator_rejects_duplicate_rows_columns_or_regions(
    cats: list[tuple[int, int]],
) -> None:
    assert not validate_solution(FOUR_BY_FOUR_REGIONS, cats)


def test_validator_rejects_repeated_region_without_touching_cats() -> None:
    regions = [
        [1, 0, 2, 3],
        [1, 2, 3, 0],
        [0, 2, 3, 1],
        [2, 3, 0, 1],
    ]

    assert not validate_solution(regions, [(0, 1), (1, 3), (2, 0), (3, 2)])


def test_returns_solutions_up_to_limit() -> None:
    solutions = solve(FOUR_BY_FOUR_REGIONS, limit=1)

    assert len(solutions) == 1
