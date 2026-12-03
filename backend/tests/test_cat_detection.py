import cv2
import numpy as np
import pytest

from app.vision.cat_detection import (
    TemplateMatcher,
    classify_cells,
    detect_cats,
    normalize_cell_image,
)


def make_cat_cell(
    background: tuple[int, int, int], *, scale: float = 1.0
) -> np.ndarray:
    image = np.full((96, 96, 3), background, dtype=np.uint8)
    ink = (15, 15, 20)
    center = (48, 48)
    cv2.ellipse(
        image,
        center,
        (int(23 * scale), int(18 * scale)),
        0,
        0,
        360,
        ink,
        cv2.FILLED,
    )
    cv2.circle(image, (48, 31), int(16 * scale), ink, cv2.FILLED)
    cv2.fillPoly(
        image,
        [
            np.array(
                [
                    [48 - int(25 * scale), 31],
                    [48 - int(20 * scale), 31 - int(20 * scale)],
                    [48 - int(10 * scale), 23],
                    [48, 31],
                ]
            ),
            np.array(
                [
                    [48, 31],
                    [48 + int(10 * scale), 23],
                    [48 + int(20 * scale), 31 - int(20 * scale)],
                    [48 + int(25 * scale), 31],
                ]
            ),
        ],
        ink,
    )
    return image


def make_board() -> list[list[np.ndarray]]:
    backgrounds = [
        [(220, 220, 240), (220, 240, 220), (240, 220, 220)],
        [(240, 235, 210), (220, 225, 245), (235, 220, 240)],
        [(220, 240, 235), (245, 220, 220), (230, 230, 230)],
    ]
    cells = [
        [np.full((96, 96, 3), backgrounds[row][column], dtype=np.uint8) for column in range(3)]
        for row in range(3)
    ]
    cells[0][1] = make_cat_cell(backgrounds[0][1])
    cells[2][0] = make_cat_cell(backgrounds[2][0], scale=0.85)

    # A dark non-cat decoration exercises foreground normalization without
    # making darkness alone sufficient to trigger a cat classification.
    cv2.rectangle(cells[1][1], (38, 38), (58, 58), (10, 10, 10), cv2.FILLED)
    return cells


def test_template_matching_detects_cats_across_colored_backgrounds() -> None:
    templates = [make_cat_cell((230, 230, 230))]
    result = detect_cats(make_board(), templates)

    assert result.cat_coordinates == [(0, 1), (2, 0)]
    assert set(result.confidence_scores) == {(0, 1), (2, 0)}
    assert all(0 <= score <= 1 for score in result.confidence_scores.values())
    assert result.cell_scores[(1, 1)] < 0.90
    assert (1, 1) in result.uncertain_cells
    assert result.debug_image.shape == (360, 360, 3)


def test_normalization_removes_colored_background_and_grid_border() -> None:
    cell = make_cat_cell((40, 120, 220))
    cv2.rectangle(cell, (0, 0), (95, 95), (0, 0, 0), 5)

    normalized = normalize_cell_image(cell)

    assert normalized.shape == (64, 64)
    assert set(np.unique(normalized)) <= {0, 255}
    assert np.count_nonzero(normalized) > 0


def test_uncertain_scores_are_flagged_and_debugged() -> None:
    class FixedScorer:
        def __init__(self) -> None:
            self.scores = iter([0.9, 0.55, 0.1, 0.2])

        def score(self, cell_image: np.ndarray) -> float:
            return next(self.scores)

    cells = [[np.full((32, 32, 3), 200, dtype=np.uint8) for _ in range(2)] for _ in range(2)]

    result = classify_cells(cells, FixedScorer())

    assert result.cat_coordinates == [(0, 0)]
    assert result.uncertain_cells == [(0, 1)]
    assert result.confidence_scores == {(0, 0): 0.9}
    assert result.cell_scores[(0, 1)] == 0.55
    assert result.debug_image.shape == (240, 240, 3)


def test_rejects_bad_templates_cells_and_scores() -> None:
    class FixedScorer:
        def __init__(self, value: float) -> None:
            self.value = value

        def score(self, cell_image: np.ndarray) -> float:
            return self.value

    with pytest.raises(ValueError, match="At least one"):
        TemplateMatcher([])
    with pytest.raises(ValueError, match="N x N"):
        classify_cells(
            [[np.zeros((16, 16, 3), dtype=np.uint8)] * 2],
            FixedScorer(0.0),
        )
    with pytest.raises(ValueError, match="finite score"):
        classify_cells(
            [[np.zeros((16, 16, 3), dtype=np.uint8)]],
            FixedScorer(float("nan")),
        )
