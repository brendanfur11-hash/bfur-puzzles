from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.services import meowdoku
from app.services.meowdoku import (
    GridNotDetectedError,
    InvalidImageError,
    recognize_screenshot,
    solve_screenshot,
)
from app.solver.validation import validate_region_layout, validate_solution


REGIONS = [
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [2, 2, 3, 3],
    [2, 2, 3, 3],
]
REGION_COLORS = [
    (40, 70, 210),
    (50, 180, 60),
    (210, 80, 40),
    (20, 200, 220),
]
CAT_COORDINATES = [(0, 1), (1, 3), (2, 0), (3, 2)]


def draw_cat(image: np.ndarray, center: tuple[int, int], scale: float) -> None:
    center_x, center_y = center
    color = (10, 10, 15)
    cv2.ellipse(
        image,
        (center_x, center_y + round(7 * scale)),
        (round(18 * scale), round(14 * scale)),
        0,
        0,
        360,
        color,
        cv2.FILLED,
    )
    cv2.circle(image, (center_x, center_y - round(6 * scale)), round(13 * scale), color, cv2.FILLED)
    cv2.fillPoly(
        image,
        [
            np.array(
                [
                    [center_x - round(13 * scale), center_y - round(10 * scale)],
                    [center_x - round(10 * scale), center_y - round(22 * scale)],
                    [center_x - round(2 * scale), center_y - round(15 * scale)],
                    [center_x, center_y - round(8 * scale)],
                ]
            ),
            np.array(
                [
                    [center_x, center_y - round(8 * scale)],
                    [center_x + round(2 * scale), center_y - round(15 * scale)],
                    [center_x + round(10 * scale), center_y - round(22 * scale)],
                    [center_x + round(13 * scale), center_y - round(10 * scale)],
                ]
            ),
        ],
        color,
    )


def make_puzzle_image() -> bytes:
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    board_start, cell_size = 40, 80
    for row in range(4):
        for column in range(4):
            x0 = board_start + column * cell_size
            y0 = board_start + row * cell_size
            image[y0 + 1 : y0 + cell_size - 1, x0 + 1 : x0 + cell_size - 1] = (
                REGION_COLORS[REGIONS[row][column]]
            )
    for line in range(5):
        coordinate = board_start + line * cell_size
        cv2.line(image, (coordinate, board_start), (coordinate, 360), (0, 0, 0), 2)
        cv2.line(image, (board_start, coordinate), (360, coordinate), (0, 0, 0), 2)
    for row, column in CAT_COORDINATES:
        center = (
            board_start + column * cell_size + cell_size // 2,
            board_start + row * cell_size + cell_size // 2,
        )
        draw_cat(image, center, 0.8)

    success, encoded = cv2.imencode(".png", image)
    assert success
    return encoded.tobytes()


def test_service_runs_vision_recognition_and_solver_pipeline(
    tmp_path, monkeypatch
) -> None:
    template = np.full((96, 96, 3), (230, 230, 230), dtype=np.uint8)
    draw_cat(template, (48, 48), 1.0)
    template_path = tmp_path / "cat.png"
    success, encoded_template = cv2.imencode(".png", template)
    assert success
    template_path.write_bytes(encoded_template.tobytes())
    monkeypatch.setattr(meowdoku, "_configured_template_directory", lambda: str(tmp_path))

    result = solve_screenshot(make_puzzle_image(), board_size=4)

    assert result.detected_cats == CAT_COORDINATES
    assert validate_region_layout(result.region_grid) == 4
    for row in range(4):
        for column in range(4):
            for other_row in range(4):
                for other_column in range(4):
                    assert (
                        result.region_grid[row][column]
                        == result.region_grid[other_row][other_column]
                    ) == (REGIONS[row][column] == REGIONS[other_row][other_column])
    assert result.solutions
    assert validate_solution(result.region_grid, result.solutions[0])


def test_service_reports_invalid_images_and_missing_grids() -> None:
    with pytest.raises(InvalidImageError):
        solve_screenshot(b"not an image", board_size=4)

    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", blank)
    assert success
    with pytest.raises(GridNotDetectedError):
        solve_screenshot(encoded.tobytes(), board_size=4)


def test_recognition_returns_conflicting_cat_candidates_for_user_correction(
    monkeypatch,
) -> None:
    monkeypatch.setattr(meowdoku, "_load_cat_templates", lambda _: ())
    monkeypatch.setattr(
        meowdoku,
        "detect_cats",
        lambda *_: SimpleNamespace(
            cat_coordinates=[(0, 0), (0, 1)],
            confidence_scores={(0, 0): 0.96, (0, 1): 0.92},
            uncertain_cells=[],
        ),
    )

    result = recognize_screenshot(make_puzzle_image(), board_size=4)

    assert result.detected_cats == [(0, 0), (0, 1)]
